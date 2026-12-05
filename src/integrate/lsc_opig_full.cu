/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with GPUMD.  If not, see <http://www.gnu.org/licenses/>.
*/

/* Codex: full-atom open-bridge sampling with independent walkers for OPIG. */

#include "force/force.cuh"
#include "lsc_opig_full.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "phonon/nep_analytic_hessian.cuh"
#include "phonon/nep_hessian_model.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using FullMatrix = std::vector<double>;

namespace
{
void require_full(bool condition, const std::string& message)
{
  if (!condition) {
    PRINT_INPUT_ERROR(message.c_str());
  }
}

template <class Iterator>
void write_values(std::ostream& output, const char* label, Iterator first, Iterator last)
{
  output << label;
  for (; first != last; ++first) {
    output << ' ' << *first;
  }
  output << '\n';
}

double safe_norm(const std::vector<double>& values)
{
  double scale = 0.0;
  for (double value : values) {
    require_full(std::isfinite(value), "OPIG full covariance contains a non-finite entry.");
    scale = std::max(scale, std::abs(value));
  }
  if (scale == 0.0) {
    return 0.0;
  }
  double sum = 0.0;
  for (double value : values) {
    const double scaled = value / scale;
    sum += scaled * scaled;
  }
  return scale * std::sqrt(sum);
}

// Elementwise leave-one-walker-out jackknife standard error and mean. Each element is
// scaled by its own magnitude before the squared sums so that mixed large/small
// scales within one matrix cannot underflow.
void jackknife_se(
  const std::vector<std::vector<double>>& samples,
  std::vector<double>& se,
  std::vector<double>& jackknife_mean)
{
  const size_t count = samples.size(), elements = samples.front().size();
  se.assign(elements, 0.0);
  jackknife_mean.assign(elements, 0.0);
  for (size_t element = 0; element < elements; ++element) {
    double scale = 0.0;
    for (const auto& sample : samples) {
      scale = std::max(scale, std::abs(sample[element]));
    }
    if (scale == 0.0) {
      continue;
    }
    double mean_scaled = 0.0;
    for (const auto& sample : samples) {
      mean_scaled += sample[element] / scale;
    }
    mean_scaled /= count;
    jackknife_mean[element] = mean_scaled * scale;
    double difference_scale = 0.0;
    for (const auto& sample : samples) {
      difference_scale =
        std::max(difference_scale, std::abs(sample[element] / scale - mean_scaled));
    }
    if (difference_scale == 0.0) {
      continue;
    }
    double sum = 0.0;
    for (const auto& sample : samples) {
      const double scaled = (sample[element] / scale - mean_scaled) / difference_scale;
      sum += scaled * scaled;
    }
    se[element] = scale * difference_scale * std::sqrt((count - 1.0) / count * sum);
  }
}

struct Cholesky {
  FullMatrix lower, inverse;
};

Cholesky factorize(const FullMatrix& matrix, int dimension)
{
  FullMatrix lower(dimension * dimension, 0.0), inverse(dimension * dimension, 0.0);
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column <= row; ++column) {
      double entry = matrix[row * dimension + column];
      for (int previous = 0; previous < column; ++previous) {
        entry -= lower[row * dimension + previous] * lower[column * dimension + previous];
      }
      if (row == column) {
        require_full(
          entry > 0.0 && std::isfinite(entry), "OPIG full covariance is not positive definite.");
        lower[row * dimension + row] = std::sqrt(entry);
      } else {
        lower[row * dimension + column] = entry / lower[column * dimension + column];
      }
    }
  }
  for (int column = 0; column < dimension; ++column) {
    inverse[column * dimension + column] = 1.0 / lower[column * dimension + column];
    for (int row = column + 1; row < dimension; ++row) {
      double sum = 0.0;
      for (int previous = column; previous < row; ++previous) {
        sum -= lower[row * dimension + previous] * inverse[previous * dimension + column];
      }
      inverse[row * dimension + column] = sum / lower[row * dimension + row];
    }
  }
  return {lower, inverse};
}

FullMatrix inverse_symmetric(const FullMatrix& matrix, int dimension, double factor)
{
  const auto factored = factorize(matrix, dimension);
  FullMatrix result(dimension * dimension, 0.0);
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column <= row; ++column) {
      double sum = 0.0;
      for (int mode = row; mode < dimension; ++mode) {
        sum +=
          factored.inverse[mode * dimension + row] * factored.inverse[mode * dimension + column];
      }
      result[row * dimension + column] = result[column * dimension + row] = factor * sum;
    }
  }
  return result;
}

// Cyclic Jacobi eigendecomposition of a symmetric matrix. values is sorted ascending; when
// vectors is not null its columns receive the matching orthonormal eigenvectors. The
// tolerance is relative to the Frobenius norm of the input, and the off-diagonal residual
// is verified after the last sweep, so an unconverged spectrum is reported instead of being
// used by the gates.
void jacobi_eigen(
  const FullMatrix& matrix, int dimension, std::vector<double>& values, FullMatrix* vectors)
{
  FullMatrix work = matrix;
  if (vectors != nullptr) {
    vectors->assign(dimension * dimension, 0.0);
    for (int index = 0; index < dimension; ++index) {
      (*vectors)[index * dimension + index] = 1.0;
    }
  }
  double largest_entry = 0.0;
  for (const double entry : matrix) {
    largest_entry = std::max(largest_entry, std::abs(entry));
  }
  double scale = 0.0;
  if (largest_entry > 0.0) {
    double sum = 0.0;
    for (const double entry : matrix) {
      const double scaled = entry / largest_entry;
      sum += scaled * scaled;
    }
    scale = largest_entry * std::sqrt(sum);
  }
  const auto off_diagonal_norm = [&work, dimension]() {
    double largest = 0.0;
    for (int row = 0; row < dimension; ++row) {
      for (int column = row + 1; column < dimension; ++column) {
        largest = std::max(largest, std::abs(work[row * dimension + column]));
      }
    }
    return largest;
  };
  for (int sweep = 0; sweep < 64; ++sweep) {
    const double tolerance = 1e-14 * scale;
    if (off_diagonal_norm() <= tolerance) {
      break;
    }
    for (int row = 0; row < dimension; ++row) {
      for (int column = row + 1; column < dimension; ++column) {
        const double entry = work[row * dimension + column];
        if (std::abs(entry) <= tolerance) {
          continue;
        }
        const double angle =
          0.5 *
          std::atan2(2.0 * entry, work[column * dimension + column] - work[row * dimension + row]);
        const double cosine = std::cos(angle), sine = std::sin(angle);
        for (int index = 0; index < dimension; ++index) {
          const double first = work[index * dimension + row];
          const double second = work[index * dimension + column];
          work[index * dimension + row] = cosine * first - sine * second;
          work[index * dimension + column] = sine * first + cosine * second;
        }
        for (int index = 0; index < dimension; ++index) {
          const double first = work[row * dimension + index];
          const double second = work[column * dimension + index];
          work[row * dimension + index] = cosine * first - sine * second;
          work[column * dimension + index] = sine * first + cosine * second;
        }
        if (vectors != nullptr) {
          for (int index = 0; index < dimension; ++index) {
            const double first = (*vectors)[index * dimension + row];
            const double second = (*vectors)[index * dimension + column];
            (*vectors)[index * dimension + row] = cosine * first - sine * second;
            (*vectors)[index * dimension + column] = sine * first + cosine * second;
          }
        }
      }
    }
  }
  require_full(
    off_diagonal_norm() <= 1e-10 * scale, "OPIG full Jacobi eigendecomposition did not converge.");
  std::vector<int> order(dimension);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&work, dimension](int left, int right) {
    return work[left * dimension + left] < work[right * dimension + right];
  });
  values.assign(dimension, 0.0);
  for (int index = 0; index < dimension; ++index) {
    values[index] = work[order[index] * dimension + order[index]];
  }
  if (vectors != nullptr) {
    FullMatrix sorted(dimension * dimension, 0.0);
    for (int index = 0; index < dimension; ++index) {
      for (int row = 0; row < dimension; ++row) {
        sorted[row * dimension + index] = (*vectors)[row * dimension + order[index]];
      }
    }
    vectors->swap(sorted);
  }
}

void symmetric_eigen(
  const FullMatrix& matrix, int dimension, std::vector<double>& values, FullMatrix& vectors)
{
  jacobi_eigen(matrix, dimension, values, &vectors);
}

std::vector<double> eigenvalues(const FullMatrix& matrix, int dimension)
{
  std::vector<double> values;
  jacobi_eigen(matrix, dimension, values, nullptr);
  return values;
}

struct Mixing {
  double split_rhat = 1.0, within_ratio = 1.0, mobility = 1.0, tau = 1.0;
  bool decayed = false;
};

Mixing mixing(const std::vector<std::vector<double>>& chains)
{
  const size_t walkers = chains.size(), length = chains.front().size();
  const size_t half = length / 2;
  require_full(half >= 2 && walkers >= 2, "OPIG full mixing diagnostics need longer chains.");
  std::vector<double> split_means(2 * walkers, 0.0), split_variances(2 * walkers, 0.0);
  for (size_t chain = 0; chain < 2 * walkers; ++chain) {
    const size_t walker = chain / 2;
    for (size_t sample = 0; sample < half; ++sample) {
      const size_t source = chain % 2 == 0 ? sample : length - half + sample;
      split_means[chain] += chains[walker][source];
    }
    split_means[chain] /= half;
    for (size_t sample = 0; sample < half; ++sample) {
      const size_t source = chain % 2 == 0 ? sample : length - half + sample;
      const double deviation = chains[walker][source] - split_means[chain];
      split_variances[chain] += deviation * deviation;
    }
    split_variances[chain] /= half - 1;
  }
  double within = 0.0, between = 0.0, grand_mean = 0.0;
  for (size_t chain = 0; chain < 2 * walkers; ++chain) {
    within += split_variances[chain];
    grand_mean += split_means[chain];
  }
  within /= 2 * walkers;
  grand_mean /= 2 * walkers;
  for (size_t chain = 0; chain < 2 * walkers; ++chain) {
    between += (split_means[chain] - grand_mean) * (split_means[chain] - grand_mean);
  }
  between /= 2 * walkers - 1;
  const double total = (half - 1.0) / half * within + between;
  Mixing result;
  if (within <= 0.0 || total <= 0.0) {
    result.split_rhat = std::numeric_limits<double>::infinity();
    result.within_ratio = 0.0;
    result.mobility = 0.0;
    result.tau = std::numeric_limits<double>::infinity();
    return result;
  }
  result.split_rhat = std::sqrt(total / within);
  result.within_ratio = within / total;
  double variance = 0.0, displacement = 0.0;
  for (const auto& chain : chains) {
    for (size_t sample = 0; sample < length; ++sample) {
      variance += (chain[sample] - grand_mean) * (chain[sample] - grand_mean);
    }
    for (size_t sample = 1; sample < length; ++sample) {
      displacement += (chain[sample] - chain[sample - 1]) * (chain[sample] - chain[sample - 1]);
    }
  }
  variance /= walkers * length;
  displacement /= walkers * (length - 1);
  if (variance <= 0.0) {
    result.mobility = 0.0;
    result.tau = std::numeric_limits<double>::infinity();
    return result;
  }
  result.mobility = 0.5 * displacement / variance;
  const size_t max_lag = std::min<size_t>(80, length / 2);
  double tau = 1.0;
  bool decayed = false, summing = true;
  for (size_t lag = 1; lag <= max_lag; ++lag) {
    double product = 0.0;
    for (const auto& chain : chains) {
      for (size_t sample = 0; sample + lag < length; ++sample) {
        product += (chain[sample] - grand_mean) * (chain[sample + lag] - grand_mean);
      }
    }
    const double rho = product / (walkers * (length - lag)) / variance;
    if (rho <= 0.05) {
      decayed = true;
    }
    if (summing) {
      if (rho <= 0.0) {
        summing = false;
      } else {
        tau += 2.0 * rho;
      }
    }
    if (decayed && !summing) {
      break;
    }
  }
  result.tau = decayed ? std::max(1.0, tau) : std::numeric_limits<double>::infinity();
  result.decayed = decayed;
  return result;
}

class Bridge
{
public:
  Bridge(
    int slices,
    double beta,
    const std::vector<int>& coordinate_atom,
    const std::vector<int>& coordinate_axis,
    const std::vector<double>& reference,
    Atom& atom,
    Box& box,
    const std::vector<Group>& group,
    Force& force,
    std::uint64_t seed,
    int walker)
    : slices_(slices),
      beta_(beta),
      dimension_(static_cast<int>(coordinate_atom.size())),
      coordinate_atom_(coordinate_atom),
      coordinate_axis_(coordinate_axis),
      reference_(reference),
      atom_(atom),
      box_(box),
      group_(group),
      force_(force),
      position_(reference),
      host_energy_(atom.number_of_atoms),
      device_position_(reference.size()),
      device_energy_(atom.number_of_atoms),
      device_force_(reference.size()),
      device_virial_(9 * static_cast<size_t>(atom.number_of_atoms)),
      rng_(seed + static_cast<std::uint64_t>(walker)),
      beads_((slices + 1) * dimension_),
      trial_beads_((slices + 1) * dimension_)
  {
    sqrt_mass_.resize(dimension_);
    for (int axis = 0; axis < dimension_; ++axis) {
      sqrt_mass_[axis] = std::sqrt(atom.cpu_mass[coordinate_atom[axis]]);
    }
    scale_.resize(slices * dimension_);
    for (int mode = 0; mode < slices; ++mode) {
      const double eigenvalue =
        mode == 0 ? 0.0
                  : 4.0 * std::sin(0.5 * PI * mode / slices) * std::sin(0.5 * PI * mode / slices);
      for (int axis = 0; axis < dimension_; ++axis) {
        scale_[mode * dimension_ + axis] =
          mode == 0 ? HBAR * std::sqrt(beta_) / sqrt_mass_[axis]
                    : HBAR * std::sqrt(beta_ / (slices * eigenvalue)) / sqrt_mass_[axis];
      }
    }
    open_sine_.resize((slices - 1) * (slices - 1));
    for (int bead = 1; bead < slices; ++bead) {
      for (int mode = 1; mode < slices; ++mode) {
        open_sine_[(bead - 1) * (slices - 1) + mode - 1] =
          std::sqrt(2.0 / slices) * std::sin(PI * bead * mode / slices);
      }
    }
    z_.resize(slices * dimension_);
    trial_.resize(z_.size());
    force_z_.resize(z_.size(), 0.0);
    velocity_.resize(z_.size());
    trial_force_.resize(z_.size());
    const double initial = walker % 2 == 0 ? 0.25 : 1.75;
    for (double& value : z_) {
      value = initial * normal_(rng_);
    }
    to_beads(z_, beads_);
    action_ = potential_and_force(beads_, force_z_);
  }

  void step(double alpha)
  {
    const double keep = std::sqrt(std::max(0.0, 1.0 - alpha * alpha));
    for (size_t index = 0; index < z_.size(); ++index) {
      trial_[index] = keep * z_[index] + alpha * normal_(rng_);
    }
    to_beads(trial_, trial_beads_);
    const double trial_action = potential(trial_beads_);
    if (std::log(uniform_(rng_)) < -(trial_action - action_)) {
      std::copy(trial_.begin(), trial_.end(), z_.begin());
      action_ = trial_action;
      std::copy(trial_beads_.begin(), trial_beads_.end(), beads_.begin());
      ++accepted_;
    }
    ++attempted_;
  }

  void step_hmc(double step_size, int n_leapfrog)
  {
    const double cosine = std::cos(step_size), sine = std::sin(step_size);
    for (double& value : velocity_) {
      value = normal_(rng_);
    }
    double current_hamiltonian =
      0.5 * std::inner_product(z_.begin(), z_.end(), z_.begin(), 0.0) +
      0.5 * std::inner_product(velocity_.begin(), velocity_.end(), velocity_.begin(), 0.0) +
      action_;
    std::copy(z_.begin(), z_.end(), trial_.begin());
    for (size_t index = 0; index < trial_.size(); ++index) {
      velocity_[index] += 0.5 * step_size * force_z_[index];
    }
    double trial_action = 0.0;
    for (int leapfrog = 0; leapfrog < n_leapfrog; ++leapfrog) {
      for (size_t index = 0; index < trial_.size(); ++index) {
        const double old = trial_[index];
        trial_[index] = cosine * old + sine * velocity_[index];
        velocity_[index] = -sine * old + cosine * velocity_[index];
      }
      to_beads(trial_, trial_beads_);
      trial_action = potential_and_force(trial_beads_, trial_force_);
      const double factor = leapfrog < n_leapfrog - 1 ? step_size : 0.5 * step_size;
      for (size_t index = 0; index < trial_.size(); ++index) {
        velocity_[index] += factor * trial_force_[index];
      }
    }
    to_beads(trial_, trial_beads_);
    const double trial_hamiltonian =
      0.5 * std::inner_product(trial_.begin(), trial_.end(), trial_.begin(), 0.0) +
      0.5 * std::inner_product(velocity_.begin(), velocity_.end(), velocity_.begin(), 0.0) +
      trial_action;
    bool finite = std::isfinite(trial_hamiltonian);
    for (double value : trial_force_) {
      finite = finite && std::isfinite(value);
    }
    if (finite && std::log(uniform_(rng_)) < -(trial_hamiltonian - current_hamiltonian)) {
      std::copy(trial_.begin(), trial_.end(), z_.begin());
      std::copy(trial_beads_.begin(), trial_beads_.end(), beads_.begin());
      std::copy(trial_force_.begin(), trial_force_.end(), force_z_.begin());
      action_ = trial_action;
      ++accepted_;
    }
    ++attempted_;
  }

  void delta(std::vector<double>& result) const
  {
    result.assign(dimension_, 0.0);
    for (int axis = 0; axis < dimension_; ++axis) {
      result[axis] = (beads_[slices_ * dimension_ + axis] - beads_[axis]) * sqrt_mass_[axis];
    }
  }

  double acceptance() const
  {
    return attempted_ ? static_cast<double>(accepted_) / attempted_ : 0.0;
  }

private:
  double potential_and_force(const std::vector<double>& beads, std::vector<double>& force_z)
  {
    force_z.assign(z_.size(), 0.0);
    host_force_.resize(reference_.size());
    double result = 0.0;
    for (int bead = 0; bead <= slices_; ++bead) {
      set_positions(beads, bead);
      device_position_.copy_from_host(position_.data());
      force_.compute(
        box_, device_position_, atom_.type, group_, device_energy_, device_force_, device_virial_);
      device_energy_.copy_to_host(host_energy_.data());
      device_force_.copy_to_host(host_force_.data());
      const double energy = std::accumulate(host_energy_.begin(), host_energy_.end(), 0.0);
      require_full(std::isfinite(energy), "OPIG full NEP evaluation returned non-finite energy.");
      const double weight = (bead == 0 || bead == slices_) ? 0.5 : 1.0;
      const double g_weight = weight * beta_ / slices_;
      result += g_weight * energy;
      const double fraction = static_cast<double>(bead) / slices_ - 0.5;
      for (int axis = 0; axis < dimension_; ++axis) {
        const double value =
          g_weight *
          host_force_[coordinate_atom_[axis] + coordinate_axis_[axis] * atom_.number_of_atoms];
        force_z[axis] += fraction * value * scale_[axis];
        if (bead > 0 && bead < slices_) {
          for (int mode = 1; mode < slices_; ++mode) {
            force_z[mode * dimension_ + axis] += open_sine_[(bead - 1) * (slices_ - 1) + mode - 1] *
                                                 value * scale_[mode * dimension_ + axis];
          }
        }
      }
    }
    return result;
  }

  void to_beads(const std::vector<double>& z, std::vector<double>& beads)
  {
    for (int bead = 0; bead <= slices_; ++bead) {
      const double fraction = static_cast<double>(bead) / slices_ - 0.5;
      for (int axis = 0; axis < dimension_; ++axis) {
        double value = scale_[axis] * z[axis] * fraction;
        for (int mode = 1; mode < slices_; ++mode) {
          if (bead > 0 && bead < slices_) {
            value += open_sine_[(bead - 1) * (slices_ - 1) + mode - 1] *
                     scale_[mode * dimension_ + axis] * z[mode * dimension_ + axis];
          }
        }
        beads[bead * dimension_ + axis] = value;
      }
    }
  }

  double potential(const std::vector<double>& beads)
  {
    double result = 0.0;
    for (int bead = 0; bead <= slices_; ++bead) {
      set_positions(beads, bead);
      device_position_.copy_from_host(position_.data());
      force_.compute(
        box_, device_position_, atom_.type, group_, device_energy_, device_force_, device_virial_);
      device_energy_.copy_to_host(host_energy_.data());
      const double energy = std::accumulate(host_energy_.begin(), host_energy_.end(), 0.0);
      require_full(std::isfinite(energy), "OPIG full NEP evaluation returned non-finite energy.");
      const double weight = (bead == 0 || bead == slices_) ? 0.5 : 1.0;
      result += weight * beta_ / slices_ * energy;
    }
    return result;
  }

  void set_positions(const std::vector<double>& beads, int bead)
  {
    // Every bead rewrites all three Cartesian components of each sampled atom, so the
    // remaining entries of position_ stay at the input structure and never need a reset.
    const int count = atom_.number_of_atoms;
    for (int active = 0; active < dimension_; ++active) {
      const int atom_index = coordinate_atom_[active];
      double point[3];
      for (int coordinate = 0; coordinate < 3; ++coordinate) {
        point[coordinate] = reference_[atom_index + coordinate * count];
      }
      point[coordinate_axis_[active]] += beads[bead * dimension_ + active];
      double fractional[3];
      for (int axis = 0; axis < 3; ++axis) {
        fractional[axis] = box_.cpu_h[9 + 3 * axis] * point[0] +
                           box_.cpu_h[10 + 3 * axis] * point[1] +
                           box_.cpu_h[11 + 3 * axis] * point[2];
        if (periodic(axis)) {
          fractional[axis] -= std::floor(fractional[axis]);
        }
      }
      for (int coordinate = 0; coordinate < 3; ++coordinate) {
        position_[atom_index + coordinate * count] =
          box_.cpu_h[3 * coordinate] * fractional[0] +
          box_.cpu_h[3 * coordinate + 1] * fractional[1] +
          box_.cpu_h[3 * coordinate + 2] * fractional[2];
      }
    }
  }

  bool periodic(int axis) const
  {
    return axis == 0 ? box_.pbc_x : axis == 1 ? box_.pbc_y : box_.pbc_z;
  }

  int slices_, dimension_;
  double beta_, action_ = 0.0;
  const std::vector<int>& coordinate_atom_;
  const std::vector<int>& coordinate_axis_;
  const std::vector<double>& reference_;
  Atom& atom_;
  Box& box_;
  const std::vector<Group>& group_;
  Force& force_;
  std::vector<double> sqrt_mass_, scale_, open_sine_;
  std::vector<double> position_, host_energy_, host_force_;
  GPU_Vector<double> device_position_, device_energy_, device_force_, device_virial_;
  std::vector<double> z_, trial_, force_z_, velocity_, trial_force_, beads_, trial_beads_;
  int accepted_ = 0, attempted_ = 0;
  std::mt19937_64 rng_;
  std::normal_distribution<double> normal_;
  std::uniform_real_distribution<double> uniform_;
};

struct Spectrum {
  int rank = 0;
  double minimum = 0.0, maximum = 0.0, condition = 0.0;
};

Spectrum spectrum(const FullMatrix& matrix, int dimension)
{
  const auto values = eigenvalues(matrix, dimension);
  Spectrum result;
  result.minimum = values.front();
  result.maximum = values.back();
  for (double value : values) {
    if (value > 1e-12 * std::max(1.0, result.maximum)) {
      ++result.rank;
    }
  }
  result.condition = result.minimum > 0.0 ? result.maximum / result.minimum
                                          : std::numeric_limits<double>::quiet_NaN();
  return result;
}

// e_com has dof x 3 columns with the mass-weighted center-of-mass directions.
// q_internal has dof x (dof - 3) columns spanning the zero-momentum internal space.
void build_com_bases(
  const std::vector<int>& active_atoms,
  const Atom& atom,
  int dimension,
  FullMatrix& e_com,
  FullMatrix& q_internal)
{
  const int atoms = static_cast<int>(active_atoms.size());
  std::vector<double> weights(atoms);
  double total_mass = 0.0;
  for (int index = 0; index < atoms; ++index) {
    total_mass += atom.cpu_mass[active_atoms[index]];
    weights[index] = std::sqrt(atom.cpu_mass[active_atoms[index]]);
  }
  int pivot = 0;
  for (int index = 0; index < atoms; ++index) {
    weights[index] /= std::sqrt(total_mass);
    if (weights[index] > weights[pivot]) {
      pivot = index;
    }
  }
  const int internal_dimension = dimension - 3;
  e_com.assign(dimension * 3, 0.0);
  q_internal.assign(dimension * internal_dimension, 0.0);
  for (int index = 0; index < atoms; ++index) {
    for (int axis = 0; axis < 3; ++axis) {
      e_com[(3 * index + axis) * 3 + axis] = weights[index];
    }
  }
  for (int column = 0, other = 0; other < atoms; ++other) {
    if (other == pivot) {
      continue;
    }
    for (int row = 0; row < atoms; ++row) {
      double entry =
        (row == other ? 1.0 : 0.0) - weights[row] * weights[other] / (1.0 + weights[pivot]);
      if (row == pivot) {
        entry = -weights[other];
      }
      for (int axis = 0; axis < 3; ++axis) {
        q_internal[(3 * row + axis) * internal_dimension + 3 * column + axis] = entry;
      }
    }
    ++column;
  }
}

// Finite-P harmonic reference for the endpoint covariance and the momentum precision.
// The Hessian is given in Cartesian SoA order (3N x 3N). Returns false when the sampled
// subspace has negative curvature, because the harmonic reference is then undefined;
// otherwise it fills the mass-weighted covariance Sigma_mw and the caller embeds it into
// the requested center-of-mass ensemble.
bool harmonic_reference_covariance(
  const FullMatrix& hessian,
  const std::vector<double>& sqrt_mass,
  int dimension,
  int slices,
  double beta,
  FullMatrix& sigma_mw)
{
  FullMatrix weighted(dimension * dimension, 0.0);
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      weighted[row * dimension + column] =
        0.5 * (hessian[row * dimension + column] + hessian[column * dimension + row]) /
        (sqrt_mass[row] * sqrt_mass[column]);
    }
  }
  std::vector<double> frequencies;
  FullMatrix modes;
  symmetric_eigen(weighted, dimension, frequencies, modes);

  // Trapezoidal potential weights on the P + 1 beads and the open-chain sine basis.
  require_full(slices >= 2, "OPIG full harmonic reference needs at least two slices.");
  const int beads = slices + 1;
  std::vector<double> weights(beads, beta / slices);
  weights[0] *= 0.5;
  weights[slices] *= 0.5;
  std::vector<double> fraction(beads);
  for (int bead = 0; bead < beads; ++bead) {
    fraction[bead] = static_cast<double>(bead) / slices - 0.5;
  }
  FullMatrix basis(beads * slices, 0.0);
  for (int bead = 0; bead < beads; ++bead) {
    basis[bead * slices] = fraction[bead];
  }
  for (int bead = 1; bead < slices; ++bead) {
    for (int mode = 1; mode < slices; ++mode) {
      basis[bead * slices + mode] = std::sqrt(2.0 / slices) * std::sin(PI * bead * mode / slices);
    }
  }
  // b_w_b[row][column] = sum_bead weights[bead] * basis[bead][row] * basis[bead][column].
  FullMatrix b_w_b(slices * slices, 0.0);
  for (int row = 0; row < slices; ++row) {
    for (int column = 0; column < slices; ++column) {
      double sum = 0.0;
      for (int bead = 0; bead < beads; ++bead) {
        sum += weights.at(bead) * basis.at(bead * slices + row) * basis.at(bead * slices + column);
      }
      b_w_b.at(row * slices + column) = sum;
    }
  }
  std::vector<double> kinetic(slices, 0.0);
  kinetic[0] = 1.0 / (beta * HBAR * HBAR);
  for (int mode = 1; mode < slices; ++mode) {
    const double eigenvalue =
      4.0 * std::sin(0.5 * PI * mode / slices) * std::sin(0.5 * PI * mode / slices);
    kinetic[mode] = slices * eigenvalue / (beta * HBAR * HBAR);
  }

  std::vector<double> variance(dimension, 0.0);
  double largest_frequency = 0.0;
  for (const double frequency : frequencies) {
    largest_frequency = std::max(largest_frequency, std::abs(frequency));
  }
  for (int index = 0; index < dimension; ++index) {
    // Modes that are zero up to rounding, such as rigid translations, contribute no
    // potential curvature; a genuinely negative mode makes the reference undefined.
    if (frequencies[index] < -1e-8 * largest_frequency) {
      return false;
    }
    const double squared = std::max(0.0, frequencies[index]);
    FullMatrix modal(slices * slices, 0.0);
    for (int row = 0; row < slices; ++row) {
      for (int column = 0; column < slices; ++column) {
        modal[row * slices + column] = squared * b_w_b[row * slices + column];
      }
      modal[row * slices + row] += kinetic[row];
    }
    const auto factored = factorize(modal, slices);
    double sum = 0.0;
    for (int mode = 0; mode < slices; ++mode) {
      sum += factored.inverse[mode * slices] * factored.inverse[mode * slices];
    }
    variance[index] = sum;
  }
  sigma_mw.assign(dimension * dimension, 0.0);
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      double sum = 0.0;
      for (int index = 0; index < dimension; ++index) {
        sum += modes[row * dimension + index] * variance[index] * modes[column * dimension + index];
      }
      sigma_mw[row * dimension + column] = sum;
    }
  }
  return true;
}
} // namespace

void lsc_opig_full::sample_momentum(
  const lsc_opig::Options& options,
  double temperature,
  const std::string& potential_file,
  const std::vector<int>& active_atoms,
  const std::string& active_axes,
  Atom& atom,
  Box& box,
  const std::vector<Group>& group,
  Force& force,
  const std::vector<double>& reference,
  std::vector<double>& velocity)
{
  const int walkers = options.walkers, samples = options.samples;
  // The sampled space is the ordered list of (atom, Cartesian axis) pairs.
  std::vector<int> coordinate_atom, coordinate_axis;
  for (int atom_index : active_atoms) {
    for (char letter : active_axes) {
      coordinate_atom.push_back(atom_index);
      coordinate_axis.push_back(letter == 'x' ? 0 : (letter == 'y' ? 1 : 2));
    }
  }
  const bool all_axes = active_axes.size() == 3;
  const int dimension = static_cast<int>(coordinate_atom.size());
  const double beta = 1.0 / (K_B * temperature);
  const bool projected = options.com_ensemble != "none";
  require_full(
    options.com_ensemble == "none" || options.com_ensemble == "zero_momentum" ||
      options.com_ensemble == "unconstrained_thermal",
    "Unknown OPIG full center-of-mass ensemble.");
  require_full(
    !projected || all_axes, "OPIG full center-of-mass ensembles require active_axes xyz.");
  require_full(
    !projected || active_atoms.size() >= 2,
    "OPIG full center-of-mass ensembles need two or more active atoms.");
  require_full(
    std::isfinite(options.ridge) && options.ridge >= 0.0,
    "OPIG full ridge must be finite and non-negative.");
  require_full(
    walkers >= 4 && samples >= 16 && options.blocks == 1 && options.thin >= 1 &&
      options.slices >= 2 && options.slices <= 128 && options.equilibration >= 0 &&
      options.step_size > 0.0 && options.max_cp_rel_se > 0.0 && options.max_cp_rel_se <= 1.0 &&
      !active_atoms.empty() && active_atoms.size() <= 64,
    "Invalid OPIG full walker options.");
  require_full(options.kernel == "hmc" || options.kernel == "pcn", "Unknown OPIG full kernel.");
  require_full(
    options.kernel == "pcn" || options.leapfrog >= 1,
    "OPIG full HMC needs at least one leapfrog step.");
  require_full(
    options.kernel == "hmc" || options.step_size <= 1.0,
    "OPIG full pCN step size must be in (0, 1].");
  require_full(
    std::isfinite(beta) && beta > 0.0, "OPIG full requires a finite positive temperature.");
  const int active_dimension = projected ? dimension - 3 : dimension;
  FullMatrix e_com, q_internal;
  if (projected) {
    build_com_bases(active_atoms, atom, dimension, e_com, q_internal);
  }
  std::vector<std::unique_ptr<Bridge>> bridges;
  bridges.reserve(walkers);
  for (int walker = 0; walker < walkers; ++walker) {
    bridges.push_back(std::make_unique<Bridge>(
      options.slices,
      beta,
      coordinate_atom,
      coordinate_axis,
      reference,
      atom,
      box,
      group,
      force,
      options.seed,
      walker));
  }
  std::vector<std::vector<std::vector<double>>> deltas(
    walkers, std::vector<std::vector<double>>(samples, std::vector<double>(dimension)));
  const auto advance = [&options](Bridge& bridge) {
    if (options.kernel == "hmc") {
      bridge.step_hmc(options.step_size, options.leapfrog);
    } else {
      bridge.step(options.step_size);
    }
  };
  for (int step = 0; step < options.equilibration; ++step) {
    for (auto& bridge : bridges) {
      advance(*bridge);
    }
  }
  for (int sample = 0; sample < samples; ++sample) {
    for (int thin = 0; thin < options.thin; ++thin) {
      for (auto& bridge : bridges) {
        advance(*bridge);
      }
    }
    for (int walker = 0; walker < walkers; ++walker) {
      bridges[walker]->delta(deltas[walker][sample]);
    }
  }
  double mean_acceptance = 0.0;
  for (const auto& bridge : bridges) {
    mean_acceptance += bridge->acceptance();
  }
  mean_acceptance /= walkers;

  // Project the mass-weighted endpoint differences onto the active (internal) space.
  std::vector<std::vector<std::vector<double>>> active_deltas(
    walkers, std::vector<std::vector<double>>(samples, std::vector<double>(active_dimension)));
  for (int walker = 0; walker < walkers; ++walker) {
    for (int sample = 0; sample < samples; ++sample) {
      const auto& delta = deltas[walker][sample];
      if (!projected) {
        active_deltas[walker][sample] = delta;
      } else {
        for (int column = 0; column < active_dimension; ++column) {
          double sum = 0.0;
          for (int row = 0; row < dimension; ++row) {
            sum += q_internal[row * active_dimension + column] * delta[row];
          }
          active_deltas[walker][sample][column] = sum;
        }
      }
    }
  }
  const int d = active_dimension;
  FullMatrix walker_covariance(walkers * d * d, 0.0), covariance(d * d, 0.0);
  for (int walker = 0; walker < walkers; ++walker) {
    for (int sample = 0; sample < samples; ++sample) {
      for (int row = 0; row < d; ++row) {
        for (int column = 0; column <= row; ++column) {
          const double product =
            active_deltas[walker][sample][row] * active_deltas[walker][sample][column];
          walker_covariance[walker * d * d + row * d + column] += product;
          if (row != column) {
            walker_covariance[walker * d * d + column * d + row] += product;
          }
        }
      }
    }
    for (int element = 0; element < d * d; ++element) {
      walker_covariance[walker * d * d + element] /= samples;
      covariance[element] += walker_covariance[walker * d * d + element] / walkers;
    }
  }
  std::vector<std::vector<double>> leave_one_out(walkers, std::vector<double>(d * d));
  for (int omitted = 0; omitted < walkers; ++omitted) {
    for (int element = 0; element < d * d; ++element) {
      double sum = 0.0;
      for (int walker = 0; walker < walkers; ++walker) {
        if (walker != omitted) {
          sum += walker_covariance[walker * d * d + element];
        }
      }
      leave_one_out[omitted][element] = sum / (walkers - 1.0);
    }
  }
  FullMatrix sigma_se_mw, sigma_jk_mean_mw;
  jackknife_se(leave_one_out, sigma_se_mw, sigma_jk_mean_mw);
  const Spectrum raw_spectrum = spectrum(covariance, d);
  require_full(
    raw_spectrum.rank == d && raw_spectrum.minimum > 0.0 && raw_spectrum.condition <= 1e6,
    "OPIG full raw endpoint covariance failed the pre-Cholesky gate.");
  // The gate above uses the raw covariance; the precision adds the ridge to it.
  auto regularized = covariance;
  for (int index = 0; index < d; ++index) {
    regularized[index * d + index] += options.ridge;
  }
  const auto precision_mw = inverse_symmetric(regularized, d, HBAR * HBAR);
  std::vector<std::vector<double>> precision_leave_one_out(walkers, std::vector<double>(d * d));
  for (int omitted = 0; omitted < walkers; ++omitted) {
    const Spectrum omitted_spectrum = spectrum(leave_one_out[omitted], d);
    require_full(
      omitted_spectrum.rank == d && omitted_spectrum.minimum > 0.0,
      "OPIG full leave-one-walker-out covariance failed the pre-Cholesky gate.");
    auto omitted_regularized = leave_one_out[omitted];
    for (int index = 0; index < d; ++index) {
      omitted_regularized[index * d + index] += options.ridge;
    }
    precision_leave_one_out[omitted] = inverse_symmetric(omitted_regularized, d, HBAR * HBAR);
  }
  FullMatrix precision_se_mw, precision_jk_mean_mw;
  jackknife_se(precision_leave_one_out, precision_se_mw, precision_jk_mean_mw);
  const double cp_rel_se = safe_norm(precision_se_mw) / safe_norm(precision_mw);
  std::vector<double> bias_scaled(d * d);
  const double precision_norm = safe_norm(precision_mw);
  for (int element = 0; element < d * d; ++element) {
    bias_scaled[element] = (walkers - 1.0) * (precision_jk_mean_mw[element] / precision_norm -
                                              precision_mw[element] / precision_norm);
  }
  const double cp_jk_bias_rel = safe_norm(bias_scaled);
  // Compare the even/odd walker groups that started from different widths.
  double init_group_ratio = 0.0;
  {
    const int even_walkers = (walkers + 1) / 2, odd_walkers = walkers / 2;
    std::vector<double> even(d * d, 0.0), odd(d * d, 0.0);
    for (int walker = 0; walker < walkers; ++walker) {
      for (int element = 0; element < d * d; ++element) {
        (walker % 2 == 0 ? even : odd)[element] += walker_covariance[walker * d * d + element];
      }
    }
    for (int element = 0; element < d * d; ++element) {
      even[element] /= even_walkers;
      odd[element] /= odd_walkers;
    }
    std::vector<double> even_se(d * d), odd_se(d * d), difference(d * d);
    for (int element = 0; element < d * d; ++element) {
      double even_variance = 0.0, odd_variance = 0.0;
      for (int walker = 0; walker < walkers; ++walker) {
        const double value = walker_covariance[walker * d * d + element];
        if (walker % 2 == 0) {
          even_variance += (value - even[element]) * (value - even[element]);
        } else {
          odd_variance += (value - odd[element]) * (value - odd[element]);
        }
      }
      even_se[element] = std::sqrt(even_variance / (even_walkers - 1.0) / even_walkers);
      odd_se[element] = std::sqrt(odd_variance / (odd_walkers - 1.0) / odd_walkers);
      difference[element] = odd[element] - even[element];
    }
    const double denominator = std::hypot(safe_norm(even_se), safe_norm(odd_se));
    const double numerator = safe_norm(difference);
    init_group_ratio = denominator > 0.0
                         ? numerator / denominator
                         : (numerator == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
  }
  require_full(
    std::isfinite(cp_rel_se) && cp_rel_se <= options.max_cp_rel_se,
    "OPIG full precision gate failed: cp_rel_se=" + std::to_string(cp_rel_se) +
      " exceeds opig_max_cp_rel_se=" + std::to_string(options.max_cp_rel_se) +
      "; increase opig_walkers or opig_samples.");
  require_full(
    std::isfinite(cp_jk_bias_rel),
    "OPIG full jackknife precision bias is non-finite: cp_jk_bias_rel=" +
      std::to_string(cp_jk_bias_rel) + ".");
  require_full(
    std::isfinite(init_group_ratio) && init_group_ratio <= 3.5,
    "OPIG full even/odd walker group covariance difference exceeded tolerance.");

  double split_rhat = 1.0, within_ratio = 1.0, mobility = 1.0, tau_max = 1.0, m_eff_min = 0.0;
  bool all_decayed = true;
  for (int element = 0; element < d; ++element) {
    std::vector<std::vector<double>> chains(walkers, std::vector<double>(samples));
    for (int walker = 0; walker < walkers; ++walker) {
      for (int sample = 0; sample < samples; ++sample) {
        chains[walker][sample] = active_deltas[walker][sample][element];
      }
    }
    const Mixing state = mixing(chains);
    split_rhat = std::max(split_rhat, state.split_rhat);
    within_ratio = std::min(within_ratio, state.within_ratio);
    mobility = std::min(mobility, state.mobility);
    all_decayed = all_decayed && state.decayed;
    if (std::isfinite(state.tau)) {
      tau_max = std::max(tau_max, state.tau);
    }
  }
  const double total_samples = static_cast<double>(walkers * samples);
  if (all_decayed) {
    m_eff_min = total_samples / tau_max;
  }
  const bool mixing_ok = all_decayed && split_rhat <= 1.10 && within_ratio >= 0.75 &&
                         mobility >= 0.02 && static_cast<double>(samples) >= 4.0 * tau_max &&
                         m_eff_min >= 20.0 * d;
  require_full(
    mixing_ok,
    "OPIG full mixing gate failed: decayed=" + std::to_string(all_decayed) + " split_rhat=" +
      std::to_string(split_rhat) + " within_ratio=" + std::to_string(within_ratio) +
      " mobility=" + std::to_string(mobility) + " tau_max=" + std::to_string(tau_max) +
      " samples=" + std::to_string(samples) + " m_eff_min=" + std::to_string(m_eff_min) +
      " required_m_eff=" + std::to_string(20.0 * d) + ".");

  std::mt19937_64 rng(options.seed + 17);
  std::normal_distribution<double> normal;
  std::vector<double> noise(d), momentum(dimension, 0.0), sub_momentum(d, 0.0);
  for (double& value : noise) {
    value = normal(rng);
  }
  const auto factored = factorize(precision_mw, d);
  for (int row = 0; row < d; ++row) {
    for (int column = 0; column <= row; ++column) {
      sub_momentum[row] += factored.lower[row * d + column] * noise[column];
    }
  }
  // lift = sqrt(m) * Q maps the active-space momentum back to physical momentum.
  for (int row = 0; row < dimension; ++row) {
    momentum[row] = 0.0;
    for (int column = 0; column < d; ++column) {
      const double lift =
        projected ? std::sqrt(atom.cpu_mass[coordinate_atom[row]]) * q_internal[row * d + column]
                  : (row == column ? std::sqrt(atom.cpu_mass[coordinate_atom[row]]) : 0.0);
      momentum[row] += lift * sub_momentum[column];
    }
  }
  if (options.com_ensemble == "unconstrained_thermal") {
    double total_mass = 0.0;
    for (int index : active_atoms) {
      total_mass += atom.cpu_mass[index];
    }
    for (int axis = 0; axis < 3; ++axis) {
      const double thermal = std::sqrt(total_mass / beta) * normal(rng);
      for (int row = 0; row < dimension; ++row) {
        if (coordinate_axis[row] == axis) {
          momentum[row] += thermal * e_com[row * 3 + axis];
        }
      }
    }
  }
  for (const double value : momentum) {
    require_full(std::isfinite(value), "OPIG full momentum draw is non-finite.");
  }
  // Embed the active-space results into the full physical coordinate space.
  FullMatrix sigma_phys(dimension * dimension, 0.0), cp_phys(dimension * dimension, 0.0);
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      double sigma_entry = 0.0, cp_entry = 0.0;
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
          const double row_lift = projected ? q_internal[row * d + i] : (row == i ? 1.0 : 0.0);
          const double column_lift =
            projected ? q_internal[column * d + j] : (column == j ? 1.0 : 0.0);
          sigma_entry += row_lift * covariance[i * d + j] * column_lift;
          cp_entry += row_lift * precision_mw[i * d + j] * column_lift;
        }
      }
      if (projected) {
        sigma_entry +=
          beta * HBAR * HBAR *
          (coordinate_axis[row] == coordinate_axis[column]
             ? e_com[row * 3 + coordinate_axis[row]] * e_com[column * 3 + coordinate_axis[column]]
             : 0.0);
      }
      const double mass_row = std::sqrt(atom.cpu_mass[coordinate_atom[row]]);
      const double mass_column = std::sqrt(atom.cpu_mass[coordinate_atom[column]]);
      sigma_phys[row * dimension + column] = sigma_entry / (mass_row * mass_column);
      cp_phys[row * dimension + column] = cp_entry * mass_row * mass_column;
    }
  }
  if (options.com_ensemble == "unconstrained_thermal") {
    for (int row = 0; row < dimension; ++row) {
      for (int column = 0; column < dimension; ++column) {
        double thermal = 0.0;
        for (int axis = 0; axis < 3; ++axis) {
          if (coordinate_axis[row] == axis && coordinate_axis[column] == axis) {
            thermal += e_com[row * 3 + axis] * e_com[column * 3 + axis];
          }
        }
        cp_phys[row * dimension + column] += std::sqrt(atom.cpu_mass[coordinate_atom[row]]) *
                                             std::sqrt(atom.cpu_mass[coordinate_atom[column]]) *
                                             thermal / beta;
      }
    }
  }
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      require_full(
        std::isfinite(sigma_phys[row * dimension + column]) &&
          std::isfinite(cp_phys[row * dimension + column]),
        "OPIG full embedded covariance or precision is non-finite.");
    }
  }
  FullMatrix sigma_se_phys(dimension * dimension, 0.0), cp_se_phys(dimension * dimension, 0.0);
  for (int row = 0; row < dimension; ++row) {
    for (int column = 0; column < dimension; ++column) {
      double sigma_entry = 0.0, cp_entry = 0.0;
      for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
          const double row_lift = projected ? q_internal[row * d + i] : (row == i ? 1.0 : 0.0);
          const double column_lift =
            projected ? q_internal[column * d + j] : (column == j ? 1.0 : 0.0);
          sigma_entry += row_lift * sigma_se_mw[i * d + j] * column_lift;
          cp_entry += row_lift * precision_se_mw[i * d + j] * column_lift;
        }
      }
      const double mass_row = std::sqrt(atom.cpu_mass[coordinate_atom[row]]);
      const double mass_column = std::sqrt(atom.cpu_mass[coordinate_atom[column]]);
      sigma_se_phys[row * dimension + column] = sigma_entry / (mass_row * mass_column);
      cp_se_phys[row * dimension + column] = cp_entry * mass_row * mass_column;
    }
  }
  double zero_momentum_residual = 0.0;
  if (options.com_ensemble == "zero_momentum") {
    double scale = 0.0;
    for (const double value : momentum) {
      scale = std::max(scale, std::abs(value));
    }
    if (scale > 0.0) {
      for (int component = 0; component < 3; ++component) {
        double sum = 0.0;
        for (int axis = 0; axis < dimension; ++axis) {
          if (coordinate_axis[axis] == component) {
            sum += momentum[axis];
          }
        }
        zero_momentum_residual = std::max(zero_momentum_residual, std::abs(sum) / scale);
      }
    }
    require_full(
      zero_momentum_residual <= 32.0 * active_atoms.size() * std::numeric_limits<double>::epsilon(),
      "OPIG full zero_momentum total momentum residual exceeded tolerance.");
  }
  velocity.assign(reference.size(), 0.0);
  for (int axis = 0; axis < dimension; ++axis) {
    velocity[coordinate_atom[axis] + coordinate_axis[axis] * atom.number_of_atoms] =
      momentum[axis] / std::sqrt(atom.cpu_mass[coordinate_atom[axis]]);
  }

  // Harmonic reference from the analytic NEP Hessian at the input configuration. This is
  // an independent estimate used to validate the sampled moments; it is not used by any gate.
  // It is skipped when the analytic Hessian is unavailable, for example for atoms that do
  // not interact at all, because the sampler itself does not depend on it.
  FullMatrix sigma_harmonic(dimension * dimension, 0.0),
    precision_harmonic(dimension * dimension, 0.0);
  bool harmonic_reference_available = false;
  {
    NEP_Hessian_Model hessian_model;
    hessian_model.initialize(potential_file.c_str());
    std::vector<double> hessian, hessian_force;
    double hessian_energy = 0.0;
    nep_hessian::Diagnostics diagnostics;
    std::string error;
    harmonic_reference_available = compute_nep_analytic_hessian(
      force, hessian_model, box, atom, hessian, hessian_force, hessian_energy, diagnostics, error);
    if (!harmonic_reference_available) {
      printf("    OPIG harmonic reference skipped: %s\n", error.c_str());
    }
    std::vector<double> hessian_active(dimension * dimension, 0.0);
    std::vector<double> hessian_sqrt_mass(dimension);
    FullMatrix sigma_reference_mw;
    if (harmonic_reference_available) {
      for (int row = 0; row < dimension; ++row) {
        for (int column = 0; column < dimension; ++column) {
          const int full_row = coordinate_atom[row] + coordinate_axis[row] * atom.number_of_atoms;
          const int full_column =
            coordinate_atom[column] + coordinate_axis[column] * atom.number_of_atoms;
          const int full_dimension = 3 * atom.number_of_atoms;
          hessian_active[row * dimension + column] =
            hessian[full_row + full_dimension * full_column];
        }
      }
      for (int axis = 0; axis < dimension; ++axis) {
        hessian_sqrt_mass[axis] = std::sqrt(atom.cpu_mass[coordinate_atom[axis]]);
      }
      harmonic_reference_available = harmonic_reference_covariance(
        hessian_active, hessian_sqrt_mass, dimension, options.slices, beta, sigma_reference_mw);
      if (!harmonic_reference_available) {
        printf(
          "    OPIG harmonic reference skipped: negative curvature in the sampled subspace.\n");
      }
    }
    if (harmonic_reference_available) {
      // Embed with the same convention as the sampled moments. For the projected
      // ensembles the reference is first restricted to the internal subspace.
      sigma_harmonic.assign(dimension * dimension, 0.0);
      precision_harmonic.assign(dimension * dimension, 0.0);
      const int reference_dimension = projected ? dimension - 3 : dimension;
      if (!projected) {
        for (int row = 0; row < dimension; ++row) {
          for (int column = 0; column < dimension; ++column) {
            sigma_harmonic[row * dimension + column] =
              sigma_reference_mw[row * dimension + column] /
              (hessian_sqrt_mass[row] * hessian_sqrt_mass[column]);
          }
        }
        const auto reference_inverse =
          inverse_symmetric(sigma_reference_mw, dimension, HBAR * HBAR);
        for (int row = 0; row < dimension; ++row) {
          for (int column = 0; column < dimension; ++column) {
            precision_harmonic[row * dimension + column] =
              reference_inverse[row * dimension + column] * hessian_sqrt_mass[row] *
              hessian_sqrt_mass[column];
          }
        }
      } else {
        FullMatrix reference_sub(reference_dimension * reference_dimension, 0.0);
        for (int row = 0; row < reference_dimension; ++row) {
          for (int column = 0; column < reference_dimension; ++column) {
            double sum = 0.0;
            for (int i = 0; i < dimension; ++i) {
              for (int j = 0; j < dimension; ++j) {
                sum += q_internal[i * reference_dimension + row] *
                       sigma_reference_mw[i * dimension + j] *
                       q_internal[j * reference_dimension + column];
              }
            }
            reference_sub[row * reference_dimension + column] = sum;
          }
        }
        const auto reference_inverse =
          inverse_symmetric(reference_sub, reference_dimension, HBAR * HBAR);
        for (int row = 0; row < dimension; ++row) {
          for (int column = 0; column < dimension; ++column) {
            double sigma_entry = 0.0, cp_entry = 0.0;
            for (int i = 0; i < reference_dimension; ++i) {
              for (int j = 0; j < reference_dimension; ++j) {
                const double row_lift = q_internal[row * reference_dimension + i];
                const double column_lift = q_internal[column * reference_dimension + j];
                sigma_entry += row_lift * reference_sub[i * reference_dimension + j] * column_lift;
                cp_entry += row_lift * reference_inverse[i * reference_dimension + j] * column_lift;
              }
            }
            double thermal_sigma = 0.0;
            if (coordinate_axis[row] == coordinate_axis[column]) {
              const int axis = coordinate_axis[row];
              thermal_sigma = e_com[row * 3 + axis] * e_com[column * 3 + axis];
            }
            sigma_entry += beta * HBAR * HBAR * thermal_sigma;
            sigma_harmonic[row * dimension + column] =
              sigma_entry / (hessian_sqrt_mass[row] * hessian_sqrt_mass[column]);
            precision_harmonic[row * dimension + column] =
              cp_entry * hessian_sqrt_mass[row] * hessian_sqrt_mass[column];
            if (options.com_ensemble == "unconstrained_thermal") {
              double thermal = 0.0;
              for (int axis = 0; axis < 3; ++axis) {
                if (coordinate_axis[row] == axis && coordinate_axis[column] == axis) {
                  thermal += e_com[row * 3 + axis] * e_com[column * 3 + axis];
                }
              }
              precision_harmonic[row * dimension + column] +=
                hessian_sqrt_mass[row] * hessian_sqrt_mass[column] * thermal / beta;
            }
          }
        }
      }
    }
  }

  std::ofstream output("lsc_opig_full.out");
  output << std::setprecision(17) << "# LSC_OPIG_FULL v1\n"
         << "walkers " << walkers << "\nsamples " << samples << "\ncp_rel_se " << cp_rel_se
         << "\ncp_jk_bias_rel " << cp_jk_bias_rel << "\nridge " << options.ridge << "\nsplit_rhat "
         << split_rhat << "\nwithin_ratio " << within_ratio << "\nmobility " << mobility
         << "\ntau_max " << tau_max << "\nm_eff_min " << m_eff_min << "\ninit_group_ratio "
         << init_group_ratio << "\nacceptance " << mean_acceptance << "\nzero_momentum_residual "
         << zero_momentum_residual << "\nrank " << raw_spectrum.rank << "\nmin_eig "
         << raw_spectrum.minimum << "\nmax_eig " << raw_spectrum.maximum << "\ncondition "
         << raw_spectrum.condition << "\nharmonic_reference "
         << (harmonic_reference_available ? 1 : 0) << '\n';
  const std::pair<const char*, const std::vector<double>*> fields[] = {
    {"sigma", &sigma_phys},
    {"sigma_se", &sigma_se_phys},
    {"precision", &cp_phys},
    {"precision_se", &cp_se_phys},
    {"sigma_harmonic", &sigma_harmonic},
    {"precision_harmonic", &precision_harmonic},
    {"momentum", &momentum}};
  for (const auto& field : fields) {
    write_values(output, field.first, field.second->begin(), field.second->end());
  }
  output.close();
  require_full(static_cast<bool>(output), "Failed writing lsc_opig_full.out.");
}
