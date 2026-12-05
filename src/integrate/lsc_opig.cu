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

/* Codex: direct open-bridge sampling, covariance statistics, Gaussian momentum draw,
   and dispatch to the independent-walker full-atom sampler (lsc_opig_full.cu). */

#include "force/force.cuh"
#include "force/nep/nep.cuh"
#include "lsc_opig.cuh"
#include "lsc_opig_full.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace
{
constexpr int max_dimension = 3;
constexpr int global_interval = 16;
using Coordinate = std::array<double, max_dimension>;
using Matrix = std::array<double, max_dimension * max_dimension>;

struct Acceptance {
  int endpoint = 0;
  int interior = 0;
  int global = 0;
  int global_attempts = 0;
};

template <class Iterator>
void write_values(std::ostream& output, const char* label, Iterator first, Iterator last)
{
  output << label;
  for (; first != last; ++first) {
    output << ' ' << *first;
  }
  output << '\n';
}

class Bridge
{
public:
  Bridge(
    int slices,
    double beta,
    const std::vector<int>& indices,
    const std::vector<int>& active_atoms,
    const std::vector<double>& reference,
    Atom& atom,
    Box& box,
    const std::vector<Group>& group,
    Force& force,
    std::uint64_t seed)
    : slices_(slices),
      dimension_(indices.size()),
      dt_(beta / slices),
      step_variance_(HBAR * HBAR * dt_),
      indices_(indices),
      active_atoms_(active_atoms),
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
      beads_(slices + 1),
      trial_(slices + 1),
      energies_(slices + 1),
      trial_energies_(slices + 1),
      rng_(seed)
  {
    for (int axis = 0; axis < dimension_; ++axis) {
      inverse_sqrt_mass_[axis] =
        1.0 / std::sqrt(atom.cpu_mass[indices_[axis] % atom.number_of_atoms]);
    }
    std::fill(energies_.begin(), energies_.end(), energy(beads_.front()));
  }

  void sweep(bool global, Acceptance& counts)
  {
    trial_.front() = beads_.front();
    trial_.back() = beads_.back();
    for (int axis = 0; axis < dimension_; ++axis) {
      const double mean = beads_[slices_ - 1][axis] - beads_[1][axis];
      const double delta = mean + std::sqrt(2.0 * step_variance_) * normal_(rng_);
      trial_.front()[axis] = -0.5 * delta;
      trial_.back()[axis] = 0.5 * delta;
    }
    trial_energies_.front() = energy(trial_.front());
    trial_energies_.back() = energy(trial_.back());
    const double endpoint_change = 0.5 * ((trial_energies_.front() - energies_.front()) +
                                          (trial_energies_.back() - energies_.back()));
    if (accept(endpoint_change)) {
      replace(0, 0);
      replace(slices_, slices_);
      ++counts.endpoint;
    }

    std::uniform_int_distribution<int> segment_size(2, std::min(8, slices_));
    const int intervals = segment_size(rng_);
    std::uniform_int_distribution<int> start(0, slices_ - intervals);
    const int left = start(rng_);
    const int right = left + intervals;
    trial_[left] = beads_[left];
    for (int bead = left + 1; bead < right; ++bead) {
      const double fraction = 1.0 / (right - bead + 1);
      const double sigma = std::sqrt(step_variance_ * (1.0 - fraction));
      for (int axis = 0; axis < dimension_; ++axis) {
        const double previous = trial_[bead - 1][axis];
        trial_[bead][axis] =
          previous + fraction * (beads_[right][axis] - previous) + sigma * normal_(rng_);
      }
    }
    counts.interior += evaluate_move(left + 1, right - 1);

    if (global) {
      const double keep = std::sqrt(0.75);
      const double delta_scale = std::sqrt(slices_ * step_variance_);
      for (int axis = 0; axis < dimension_; ++axis) {
        const double endpoint = 0.5 * delta_scale * normal_(rng_);
        double previous = -endpoint;
        trial_.front()[axis] = keep * beads_.front()[axis] - 0.5 * endpoint;
        for (int bead = 1; bead < slices_; ++bead) {
          const double fraction = 1.0 / (slices_ - bead + 1);
          previous += fraction * (endpoint - previous) +
                      std::sqrt(step_variance_ * (1.0 - fraction)) * normal_(rng_);
          trial_[bead][axis] = keep * beads_[bead][axis] + 0.5 * previous;
        }
        trial_.back()[axis] = keep * beads_.back()[axis] + 0.5 * endpoint;
      }
      counts.global += evaluate_move(0, slices_);
      ++counts.global_attempts;
    }
  }

  Coordinate displacement() const
  {
    Coordinate delta{};
    for (int axis = 0; axis < dimension_; ++axis) {
      delta[axis] = 2.0 * beads_.back()[axis];
    }
    return delta;
  }

  Coordinate draw_momentum(const Matrix& precision)
  {
    Matrix lower{};
    for (int row = 0; row < dimension_; ++row) {
      for (int column = 0; column <= row; ++column) {
        double entry = precision[row * dimension_ + column];
        for (int previous = 0; previous < column; ++previous) {
          entry -= lower[row * dimension_ + previous] * lower[column * dimension_ + previous];
        }
        if (row == column && (!(entry > 0.0) || !std::isfinite(entry))) {
          PRINT_INPUT_ERROR("OPIG endpoint covariance is not positive definite; sample longer.");
        }
        lower[row * dimension_ + column] =
          row == column ? std::sqrt(entry) : entry / lower[column * dimension_ + column];
      }
    }
    Coordinate momentum{};
    for (int row = dimension_ - 1; row >= 0; --row) {
      double entry = normal_(rng_);
      for (int column = row + 1; column < dimension_; ++column) {
        entry -= lower[column * dimension_ + row] * momentum[column];
      }
      momentum[row] = entry / lower[row * dimension_ + row];
      if (!std::isfinite(momentum[row])) {
        PRINT_INPUT_ERROR("OPIG sampled a non-finite momentum.");
      }
    }
    return momentum;
  }

  std::uint64_t energy_evaluations() const { return energy_evaluations_; }

private:
  double energy(const Coordinate& offset)
  {
    const int count = atom_.number_of_atoms;
    const int periodic[] = {box_.pbc_x, box_.pbc_y, box_.pbc_z};
    const double* cell = box_.cpu_h;
    for (int index : active_atoms_) {
      Coordinate point{reference_[index], reference_[index + count], reference_[index + 2 * count]};
      for (int coordinate = 0; coordinate < dimension_; ++coordinate) {
        if (indices_[coordinate] % count == index) {
          point[indices_[coordinate] / count] +=
            inverse_sqrt_mass_[coordinate] * offset[coordinate];
        }
      }
      Coordinate image{};
      for (int axis = 0; axis < 3; ++axis) {
        if (periodic[axis]) {
          image[axis] =
            std::floor(std::inner_product(point.begin(), point.end(), cell + 9 + 3 * axis, 0.0));
        }
      }
      for (int axis = 0; axis < 3; ++axis) {
        position_[index + axis * count] =
          point[axis] - std::inner_product(image.begin(), image.end(), cell + 3 * axis, 0.0);
      }
    }
    device_position_.copy_from_host(position_.data());
    force_.compute(
      box_, device_position_, atom_.type, group_, device_energy_, device_force_, device_virial_);
    device_energy_.copy_to_host(host_energy_.data());
    ++energy_evaluations_;
    const double value = std::accumulate(host_energy_.begin(), host_energy_.end(), 0.0);
    if (!std::isfinite(value)) {
      PRINT_INPUT_ERROR("OPIG NEP evaluation returned non-finite energy.");
    }
    return value;
  }

  bool accept(double potential_change)
  {
    return std::log(uniform_(rng_)) < -dt_ * potential_change;
  }

  void replace(int first, int last)
  {
    for (int bead = first; bead <= last; ++bead) {
      beads_[bead] = trial_[bead];
      energies_[bead] = trial_energies_[bead];
    }
  }

  bool evaluate_move(int first, int last)
  {
    double change = 0.0;
    for (int bead = first; bead <= last; ++bead) {
      trial_energies_[bead] = energy(trial_[bead]);
      const double weight = (bead == 0 || bead == slices_) ? 0.5 : 1.0;
      change += weight * (trial_energies_[bead] - energies_[bead]);
    }
    if (!accept(change)) {
      return false;
    }
    replace(first, last);
    return true;
  }

  int slices_, dimension_;
  double dt_, step_variance_;
  const std::vector<int>& indices_;
  const std::vector<int>& active_atoms_;
  const std::vector<double>& reference_;
  Atom& atom_;
  Box& box_;
  const std::vector<Group>& group_;
  Force& force_;
  Coordinate inverse_sqrt_mass_{};
  std::vector<double> position_, host_energy_;
  GPU_Vector<double> device_position_, device_energy_, device_force_, device_virial_;
  std::vector<Coordinate> beads_, trial_;
  std::vector<double> energies_, trial_energies_;
  std::uint64_t energy_evaluations_ = 0;
  std::mt19937_64 rng_;
  std::normal_distribution<double> normal_;
  std::uniform_real_distribution<double> uniform_;
};

} // namespace

void lsc_opig::sample_momentum(
  const Options& options,
  double temperature,
  bool dispersion,
  const std::string& potential_file,
  const std::vector<int>& active_atoms,
  const std::string& active_axes,
  int fixed_group,
  int fixed_grouping_method,
  Atom& atom,
  Box& box,
  const std::vector<Group>& group,
  Force& force,
  const std::vector<double>& reference,
  std::vector<double>& velocity)
{
  if (options.walkers > 0) {
    if (
      active_atoms.empty() || active_atoms.size() > 64 || active_axes.empty() || fixed_group >= 0 ||
      dispersion || force.get_number_of_potentials() != 1 ||
      !dynamic_cast<NEP*>(&force.get_potential(0)) || force.get_potential(0).nep_model_type != 0 ||
      force.get_potential(0).ilp_flag != 0) {
      PRINT_INPUT_ERROR(
        "OPIG walkers require one ordinary single-GPU NEP energy model and no fixed atoms.");
    }
    for (int atom_index : active_atoms) {
      if (
        atom_index < 0 || atom_index >= atom.number_of_atoms ||
        !(atom.cpu_mass[atom_index] > 0.0) || !std::isfinite(atom.cpu_mass[atom_index])) {
        PRINT_INPUT_ERROR("Invalid OPIG active atom or mass.");
      }
    }
    lsc_opig_full::sample_momentum(
      options,
      temperature,
      potential_file,
      active_atoms,
      active_axes,
      atom,
      box,
      group,
      force,
      reference,
      velocity);
    return;
  }
  if (
    dispersion || force.get_number_of_potentials() != 1 ||
    !dynamic_cast<NEP*>(&force.get_potential(0)) || force.get_potential(0).nep_model_type != 0 ||
    force.get_potential(0).ilp_flag != 0) {
    PRINT_INPUT_ERROR(
      "sampling opig requires one ordinary single-GPU NEP energy model without DFT-D3.");
  }
  const double beta = 1.0 / (K_B * temperature);
  if (!(temperature > 0.0) || !(beta > 0.0) || !std::isfinite(beta)) {
    PRINT_INPUT_ERROR("sampling opig requires a finite positive temperature.");
  }
  if (
    options.slices < 2 || options.slices > 128 || options.equilibration < 0 || options.blocks < 2 ||
    options.samples / options.blocks < 2 || options.samples % options.blocks != 0) {
    PRINT_INPUT_ERROR("Invalid OPIG slices, equilibration, samples, or block count.");
  }
  if (active_atoms.empty() || active_atoms.size() * active_axes.size() > max_dimension) {
    PRINT_INPUT_ERROR(
      "sampling opig requires explicit active_atoms and at most three active coordinates.");
  }
  std::vector<int> indices;
  for (int atom_index : active_atoms) {
    if (atom_index >= atom.number_of_atoms) {
      PRINT_INPUT_ERROR("OPIG active_atoms contains an out-of-range atom index.");
    }
    if (fixed_group >= 0 && group[fixed_grouping_method].cpu_label[atom_index] == fixed_group) {
      PRINT_INPUT_ERROR("OPIG active_atoms must exclude fixed atoms.");
    }
    if (!(atom.cpu_mass[atom_index] > 0.0) || !std::isfinite(atom.cpu_mass[atom_index])) {
      PRINT_INPUT_ERROR("OPIG active atoms require finite positive masses.");
    }
    for (char axis : active_axes) {
      indices.push_back(atom_index + (axis - 'x') * atom.number_of_atoms);
    }
  }

  Bridge bridge(
    options.slices, beta, indices, active_atoms, reference, atom, box, group, force, options.seed);
  Acceptance warmup;
  for (int step = 0; step < options.equilibration; ++step) {
    bridge.sweep(step % global_interval == 0, warmup);
  }

  const int dimension = indices.size();
  const int elements = dimension * dimension;
  const int block_size = options.samples / options.blocks;
  std::vector<Matrix> blocks(options.blocks);
  Matrix precision{};
  Acceptance counts;
  for (int sample = 0; sample < options.samples; ++sample) {
    bridge.sweep(sample % global_interval == 0, counts);
    const Coordinate delta = bridge.displacement();
    for (int row = 0; row < dimension; ++row) {
      for (int column = 0; column < dimension; ++column) {
        blocks[sample / block_size][row * dimension + column] += delta[row] * delta[column];
      }
    }
  }
  if (counts.endpoint == 0 && counts.global == 0) {
    PRINT_INPUT_ERROR("OPIG accepted no production endpoint moves; check sampling settings.");
  }
  for (Matrix& block : blocks) {
    for (int element = 0; element < elements; ++element) {
      block[element] /= block_size * HBAR * HBAR;
      precision[element] += block[element] / options.blocks;
    }
  }
  Matrix error{};
  for (int element = 0; element < elements; ++element) {
    double sum = 0.0;
    for (const Matrix& block : blocks) {
      const double deviation = block[element] - precision[element];
      sum += deviation * deviation;
    }
    error[element] = std::sqrt(sum / (static_cast<double>(options.blocks) * (options.blocks - 1)));
  }
  const Coordinate momentum = bridge.draw_momentum(precision);
  velocity.assign(reference.size(), 0.0);
  for (int axis = 0; axis < dimension; ++axis) {
    velocity[indices[axis]] =
      momentum[axis] / std::sqrt(atom.cpu_mass[indices[axis] % atom.number_of_atoms]);
  }

  std::ofstream output("lsc_opig_bridge.out");
  output << std::setprecision(17) << "# LSC_OPIG_BRIDGE v1\n"
         << "dimension " << dimension << "\nslices " << options.slices << "\nsamples "
         << options.samples << "\nblocks " << options.blocks << "\nendpoint_accepts "
         << counts.endpoint << "\ninterior_accepts " << counts.interior << "\nglobal_accepts "
         << counts.global << "\nglobal_attempts " << counts.global_attempts
         << "\nenergy_evaluations " << bridge.energy_evaluations() << '\n';
  write_values(output, "indices", indices.begin(), indices.end());
  write_values(output, "precision", precision.begin(), precision.begin() + elements);
  write_values(output, "precision_se", error.begin(), error.begin() + elements);
  write_values(output, "momentum", momentum.begin(), momentum.begin() + dimension);
  output.close();
  if (!output) {
    PRINT_INPUT_ERROR("Failed writing lsc_opig_bridge.out.");
  }
}
