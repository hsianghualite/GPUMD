/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU General Public License for more details.
    You should have received a copy of the GNU General Public License
    along with GPUMD. If not, see <http://www.gnu.org/licenses/>.
*/

/* Codex: analytic NEP local modes, paired momenta and linear and cubic Kubo currents. */

#include "force/force.cuh"
#include "lsc_local_gaussian.cuh"
#include "measure/transport/compute_heat.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "phonon/nep_analytic_hessian.cuh"
#include "phonon/nep_hessian_model.cuh"
#include "utilities/common.cuh"
#include "utilities/cusolver_wrapper.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <utility>

namespace
{
using Current = std::array<double, 3>;

void project_translations(double* column, const std::vector<double>& unit_translation)
{
  const size_t atoms = unit_translation.size();
  for (int axis = 0; axis < 3; ++axis) {
    double* block = column + axis * atoms;
    const double overlap =
      std::inner_product(unit_translation.begin(), unit_translation.end(), block, 0.0);
    for (size_t atom = 0; atom < atoms; ++atom) {
      block[atom] -= overlap * unit_translation[atom];
    }
  }
}

double variance_factor(double eigenvalue, double thermal_energy, bool harmonic)
{
  if (!std::isfinite(eigenvalue)) {
    PRINT_INPUT_ERROR("LGA/LHA eigensolver returned a non-finite eigenvalue.");
  }
  if (std::abs(eigenvalue) <= 1e-10) {
    return 1.0;
  }
  const double half = 0.5 * HBAR * std::sqrt(std::abs(eigenvalue)) / thermal_energy;
  if (!(half > 0.0) || !std::isfinite(half)) {
    PRINT_INPUT_ERROR("LGA/LHA encountered an invalid beta*hbar*abs(omega).");
  }
  if (eigenvalue > 0.0) {
    return half / std::tanh(half);
  }
  if (!harmonic) {
    return std::tanh(half) / half;
  }
  if (half >= 0.5 * PI) {
    PRINT_INPUT_ERROR("LHA requires beta*hbar*abs(omega) < pi for every imaginary mode.");
  }
  return half / std::tan(half);
}

Current
compute_linear_current(const std::vector<double>& velocity, Force& force, Box& box, Atom& atom)
{
  const size_t atoms = atom.number_of_atoms;
  GPU_Vector<double> position(3 * atoms), paired_velocity(3 * atoms);
  GPU_Vector<double> energy(atoms), forces(3 * atoms), virial(9 * atoms), heat(5 * atoms);
  position.copy_from_device(atom.position_per_atom.data());
  paired_velocity.copy_from_host(velocity.data());
  const std::vector<Group> groups;
  force.compute(box, position, atom.type, groups, energy, forces, virial);
  compute_heat(virial, paired_velocity, heat);
  std::vector<double> potential(atoms), heat_host(5 * atoms);
  energy.copy_to_host(potential.data());
  heat.copy_to_host(heat_host.data());
  Current current{};
  for (size_t index = 0; index < atoms; ++index) {
    current[0] += heat_host[index] + heat_host[index + atoms];
    current[1] += heat_host[index + 2 * atoms] + heat_host[index + 3 * atoms];
    current[2] += heat_host[index + 4 * atoms];
    for (int axis = 0; axis < 3; ++axis) {
      current[axis] += potential[index] * velocity[index + axis * atoms];
    }
  }
  for (double component : current) {
    if (!std::isfinite(component)) {
      PRINT_INPUT_ERROR("LGA/LHA linear Kubo current is not finite.");
    }
  }
  return current;
}

void write_current(const char* filename, int seed, const Current& current)
{
  std::ofstream output(filename);
  output << "seed,Ax_eVA_ps,Ay_eVA_ps,Az_eVA_ps\n" << std::setprecision(17) << seed;
  for (double component : current) {
    output << ',' << component / (TIME_UNIT_CONVERSION * 1e-3);
  }
  output << '\n';
  output.close();
  if (!output) {
    PRINT_INPUT_ERROR((std::string("Failed writing ") + filename + '.').c_str());
  }
}

Current compute_cubic_current(
  const std::vector<double>& eigenvalues,
  const std::vector<double>& matrix,
  const std::vector<double>& forces,
  const std::vector<double>& momentum,
  const std::vector<double>& roots,
  const std::vector<double>& translations,
  double thermal_energy)
{
  const size_t atoms = roots.size();
  const size_t dimension = eigenvalues.size();
  std::vector<double> gradient(dimension), modal_p(dimension), modal_shift(dimension);
  std::vector<double> frequency_scaled(dimension), normalization(dimension);
  std::vector<std::array<double, 9>> covariance(atoms);
  for (size_t row = 0; row < dimension; ++row) {
    gradient[row] = -forces[row] / roots[row % atoms];
  }
  project_translations(gradient.data(), translations);
  for (size_t mode = 0; mode < dimension; ++mode) {
    const double eigenvalue = eigenvalues[mode];
    const double* column = matrix.data() + dimension * mode;
    const double modal_gradient = std::inner_product(gradient.begin(), gradient.end(), column, 0.0);
    if (eigenvalue < -1e-10) {
      PRINT_INPUT_ERROR("Kinetic-cubic Kubo insertion requires nonnegative internal curvature.");
    }
    if (
      !std::isfinite(modal_gradient) || (eigenvalue <= 1e-10 && std::abs(modal_gradient) > 1e-8)) {
      PRINT_INPUT_ERROR("Kinetic-cubic Kubo insertion requires finite gradients and zero gradient "
                        "along free modes.");
    }
    const double frequency = eigenvalue > 1e-10 ? std::sqrt(eigenvalue) : 0.0;
    const double quantum = HBAR * frequency;
    frequency_scaled[mode] = quantum / thermal_energy;
    normalization[mode] = 1.0 + std::exp(-frequency_scaled[mode]);
    if (!std::isfinite(frequency_scaled[mode])) {
      PRINT_INPUT_ERROR("Kinetic-cubic Kubo insertion encountered a non-finite beta*hbar*omega.");
    }
    modal_p[mode] = std::inner_product(momentum.begin(), momentum.end(), column, 0.0);
    if (frequency == 0.0) {
      continue;
    }
    modal_shift[mode] = modal_gradient / frequency;
    const double variance = 0.5 * quantum * std::tanh(0.5 * frequency_scaled[mode]);
    for (size_t atom = 0; atom < atoms; ++atom) {
      for (int axis = 0; axis < 3; ++axis) {
        for (int other = 0; other < 3; ++other) {
          covariance[atom][3 * axis + other] +=
            variance * column[atom + axis * atoms] * column[atom + other * atoms];
        }
      }
    }
  }

  std::vector<double> real(dimension), imag(dimension);
  auto integrand = [&](double fraction) {
    std::fill(real.begin(), real.end(), 0.0);
    std::fill(imag.begin(), imag.end(), 0.0);
    for (size_t mode = 0; mode < dimension; ++mode) {
      const double scaled = frequency_scaled[mode];
      const double low = std::exp(-fraction * scaled) / normalization[mode];
      const double difference = std::expm1(-(1.0 - 2.0 * fraction) * scaled);
      const double real_mode = modal_p[mode] * low * (2.0 + difference);
      const double imag_mode = modal_shift[mode] * low * difference;
      const double* column = matrix.data() + dimension * mode;
      for (size_t row = 0; row < dimension; ++row) {
        real[row] += column[row] * real_mode;
        imag[row] += column[row] * imag_mode;
      }
    }
    Current current{};
    for (size_t atom = 0; atom < atoms; ++atom) {
      const auto& cov = covariance[atom];
      double norm_trace = cov[0] + cov[4] + cov[8];
      double dot = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        const size_t row = atom + axis * atoms;
        norm_trace += real[row] * real[row] - imag[row] * imag[row];
        dot += real[row] * imag[row];
      }
      for (int axis = 0; axis < 3; ++axis) {
        const size_t row = atom + axis * atoms;
        double cov_real = 0.0;
        for (int other = 0; other < 3; ++other) {
          cov_real += cov[3 * axis + other] * real[atom + other * atoms];
        }
        current[axis] +=
          (norm_trace * real[row] - 2.0 * dot * imag[row] + 2.0 * cov_real) / (2.0 * roots[atom]);
      }
    }
    return current;
  };

  const double scale =
    std::max(1.0, *std::max_element(frequency_scaled.begin(), frequency_scaled.end()));
  const double limit = std::log1p(0.5 * scale);
  const double nodes[] = {
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363};
  const double weights[] = {
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
  Current previous{};
  int panels = static_cast<int>(std::ceil(limit));
  for (int refinement = 0; refinement < 7; ++refinement, panels *= 2) {
    Current current{};
    const double width = limit / panels;
    for (int panel = 0; panel < panels; ++panel) {
      for (int node = 0; node < 4; ++node) {
        for (int side : {-1, 1}) {
          const double coordinate = (panel + 0.5 + 0.5 * side * nodes[node]) * width;
          const auto value = integrand(std::expm1(coordinate) / scale);
          const double weight = weights[node] * width * (std::exp(coordinate) / scale);
          for (int axis = 0; axis < 3; ++axis) {
            current[axis] += weight * value[axis];
          }
        }
      }
    }
    bool converged = refinement > 0;
    for (int axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(current[axis])) {
        PRINT_INPUT_ERROR("Kinetic-cubic Kubo current is not finite.");
      }
      converged = converged && std::abs(current[axis] - previous[axis]) <=
                                 1e-13 + 1e-10 * std::abs(current[axis]);
    }
    if (converged) {
      return current;
    }
    previous = current;
  }
  PRINT_INPUT_ERROR("Kinetic-cubic Kubo integration did not converge.");
  return {};
}
} // namespace

std::vector<double> lsc_local_gaussian::sample(
  bool harmonic,
  bool kinetic_cubic,
  double temperature,
  int seed,
  const std::string& potential_file,
  bool dispersion,
  Force& force,
  Box& box,
  Atom& atom)
{
  const double thermal_energy = K_B * temperature;
  if (!(thermal_energy > 0.0) || !std::isfinite(thermal_energy)) {
    PRINT_INPUT_ERROR("LGA/LHA requires a finite positive temperature.");
  }
  if (
    atom.number_of_atoms < 2 || potential_file.empty() || dispersion ||
    force.get_number_of_potentials() != 1 || !dynamic_cast<NEP*>(&force.get_potential(0)) ||
    force.get_potential(0).nep_model_type != 0 || force.get_potential(0).ilp_flag != 0) {
    PRINT_INPUT_ERROR("LGA/LHA requires at least two atoms and one ordinary single-GPU NEP energy "
                      "model without DFT-D3.");
  }

  const size_t atoms = atom.number_of_atoms;
  const size_t dimension = 3 * atoms;
  std::vector<double> roots(atoms), translations(atoms);
  double total_mass = 0.0;
  for (size_t index = 0; index < atoms; ++index) {
    const double mass = atom.cpu_mass[index];
    if (!(mass > 0.0) || !std::isfinite(mass)) {
      PRINT_INPUT_ERROR("LGA/LHA requires finite positive masses.");
    }
    roots[index] = std::sqrt(mass);
    total_mass += mass;
  }
  if (!std::isfinite(total_mass)) {
    PRINT_INPUT_ERROR("LGA/LHA requires a finite total mass.");
  }
  const double root_total_mass = std::sqrt(total_mass);
  for (size_t index = 0; index < atoms; ++index) {
    translations[index] = roots[index] / root_total_mass;
  }

  NEP_Hessian_Model model;
  model.initialize(potential_file.c_str());
  std::vector<double> matrix, forces;
  double energy;
  nep_hessian::Diagnostics diagnostics;
  std::string error;
  if (!compute_nep_analytic_hessian(
        force, model, box, atom, matrix, forces, energy, diagnostics, error)) {
    PRINT_INPUT_ERROR(error.c_str());
  }
  for (size_t column = 0; column < dimension; ++column) {
    for (size_t row = column; row < dimension; ++row) {
      const double weighted =
        0.5 * (matrix[row + dimension * column] + matrix[column + dimension * row]) /
        (roots[row % atoms] * roots[column % atoms]);
      matrix[row + dimension * column] = matrix[column + dimension * row] = weighted;
    }
  }
  for (size_t column = 0; column < dimension; ++column) {
    project_translations(matrix.data() + dimension * column, translations);
  }
  for (size_t row = 0; row < dimension; ++row) {
    for (size_t column = 0; column < row; ++column) {
      std::swap(matrix[row + dimension * column], matrix[column + dimension * row]);
    }
  }
  for (size_t column = 0; column < dimension; ++column) {
    project_translations(matrix.data() + dimension * column, translations);
  }

  std::vector<double> eigenvalues(dimension);
#ifdef USE_HIP
  std::vector<double> eigenvectors(matrix.size());
  eigenvectors_symmetric_Jacobi(dimension, matrix.data(), eigenvalues.data(), eigenvectors.data());
  matrix.swap(eigenvectors);
#else
  {
    GPU_Vector<double> vectors(matrix.size()), values(dimension);
    vectors.copy_from_host(matrix.data());
    if (eigenvectors_symmetric_device(dimension, vectors.data(), values.data(), nullptr) != 0) {
      PRINT_INPUT_ERROR("LGA/LHA symmetric eigensolver failed.");
    }
    values.copy_to_host(eigenvalues.data());
    vectors.copy_to_host(matrix.data());
  }
#endif

  std::mt19937_64 rng(seed);
  std::normal_distribution<double> normal;
  std::vector<double> velocity(dimension, 0.0), paired(dimension, 0.0);
  for (size_t mode = 0; mode < dimension; ++mode) {
    const double factor = variance_factor(eigenvalues[mode], thermal_energy, harmonic);
    const double momentum = std::sqrt(thermal_energy * factor) * normal(rng);
    const double kubo_momentum = momentum / factor;
    for (size_t row = 0; row < dimension; ++row) {
      const double component = matrix[row + dimension * mode];
      velocity[row] += component * momentum;
      paired[row] += component * kubo_momentum;
    }
  }
  project_translations(velocity.data(), translations);
  project_translations(paired.data(), translations);
  Current kinetic{};
  if (kinetic_cubic) {
    kinetic = compute_cubic_current(
      eigenvalues, matrix, forces, velocity, roots, translations, thermal_energy);
  }
  for (size_t row = 0; row < dimension; ++row) {
    velocity[row] /= roots[row % atoms];
    paired[row] /= roots[row % atoms];
    if (!std::isfinite(velocity[row]) || !std::isfinite(paired[row])) {
      PRINT_INPUT_ERROR("LGA/LHA sampled a non-finite velocity.");
    }
  }
  const auto linear = compute_linear_current(paired, force, box, atom);
  if (kinetic_cubic) {
    Current total{};
    for (int axis = 0; axis < 3; ++axis) {
      total[axis] = linear[axis] + kinetic[axis];
      if (!std::isfinite(total[axis])) {
        PRINT_INPUT_ERROR("LGA/LHA total Kubo current is not finite.");
      }
    }
    write_current("kinetic_kubo.csv", seed, kinetic);
    write_current("kubo.csv", seed, total);
  }
  write_current("linear_kubo.csv", seed, linear);
  return velocity;
}
