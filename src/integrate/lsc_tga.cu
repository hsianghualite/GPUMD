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

/*----------------------------------------------------------------------------80
Thermal Gaussian Approximation sampler with the analytic NEP Hessian.

Major contributors:
  Codex: TGA subspace propagator, harmonic independence Metropolis-Hastings,
         packet phase-point sampling and packet metadata output.
------------------------------------------------------------------------------*/

#include "force/force.cuh"
#include "integrate/lsc_tga.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "phonon/nep_analytic_hessian.cuh"
#include "phonon/nep_hessian_model.cuh"
#include "utilities/common.cuh"
#include "utilities/cusolver_wrapper.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace
{

struct PacketState {
  std::vector<double> width_inverse; // (D, D) column-major
  std::vector<double> centre;        // (D,)
  double log_norm = 0.0;
  int ode_steps = 0;
};

struct SubspaceEvaluator {
  int number_of_atoms = 0;
  int dimension = 0;
  std::vector<double> basis_over_sqrt_mass; // (3N, D) column-major, B = M^{-1/2} E
  std::vector<double> reference_position;   // (3N,) SoA
  std::vector<double> position_workspace;   // (3N,) SoA
  Force* force = nullptr;
  Box* box = nullptr;
  Atom* atom = nullptr;
  NEP_Hessian_Model* model = nullptr;
  std::vector<double> hessian_soa;
  std::vector<double> force_soa;
  nep_hessian::Diagnostics diagnostics;
  std::string error;
  double potential_energy = 0.0;
  double force_norm = 0.0;
  double stiffness_trace = 0.0;

  // Maps a mass-weighted subspace vector to Cartesian SoA positions and
  // evaluates V, the subspace gradient g = -B^T F and H_sub = B^T H B.
  bool evaluate(
    const std::vector<double>& y, std::vector<double>& gradient, std::vector<double>& hessian)
  {
    std::fill(position_workspace.begin(), position_workspace.end(), 0.0);
    for (int column = 0; column < dimension; ++column) {
      const double coefficient = y[column];
      for (int row = 0; row < 3 * number_of_atoms; ++row) {
        position_workspace[row] +=
          basis_over_sqrt_mass[row + static_cast<size_t>(3 * number_of_atoms) * column] *
          coefficient;
      }
    }
    for (int row = 0; row < 3 * number_of_atoms; ++row) {
      position_workspace[row] += reference_position[row];
    }
    atom->position_per_atom.copy_from_host(position_workspace.data());
    const bool passed = compute_nep_analytic_hessian(
      *force, *model, *box, *atom, hessian_soa, force_soa, potential_energy, diagnostics, error);
    if (!passed) {
      return false;
    }

    const int rows = 3 * number_of_atoms;
    gradient.assign(dimension, 0.0);
    hessian.assign(static_cast<size_t>(dimension) * dimension, 0.0);
    for (int column = 0; column < dimension; ++column) {
      for (int row = 0; row < rows; ++row) {
        gradient[column] -=
          basis_over_sqrt_mass[row + static_cast<size_t>(rows) * column] * force_soa[row];
      }
    }
    for (int column = 0; column < dimension; ++column) {
      for (int row = 0; row < dimension; ++row) {
        double value = 0.0;
        for (int k = 0; k < rows; ++k) {
          const double b_column = basis_over_sqrt_mass[k + static_cast<size_t>(rows) * column];
          if (b_column == 0.0) {
            continue;
          }
          double row_sum = 0.0;
          for (int m = 0; m < rows; ++m) {
            row_sum += hessian_soa[static_cast<size_t>(k) * rows + m] *
                       basis_over_sqrt_mass[m + static_cast<size_t>(rows) * row];
          }
          value += b_column * row_sum;
        }
        hessian[row + static_cast<size_t>(dimension) * column] = value;
      }
    }
    force_norm = 0.0;
    for (int k = 0; k < dimension; ++k) {
      force_norm += gradient[k] * gradient[k];
    }
    force_norm = std::sqrt(force_norm);
    stiffness_trace = 0.0;
    for (int k = 0; k < dimension; ++k) {
      stiffness_trace += hessian[k + static_cast<size_t>(dimension) * k];
    }
    return true;
  }
};

// Dormand-Prince 5(4) coefficients.
constexpr double DOPRI_A[7][6] = {
  {0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
  {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0},
  {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0},
  {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0},
  {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0},
  {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0},
  {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0}};
constexpr double DOPRI_B4[7] = {
  5179.0 / 57600.0,
  0.0,
  7571.0 / 16695.0,
  393.0 / 640.0,
  -92097.0 / 339200.0,
  187.0 / 2100.0,
  1.0 / 40.0};

struct Workspace {
  int dimension = 0;
  int state_size = 0;
  std::vector<double> gradient;
  std::vector<double> hessian;
  std::vector<double> derivative;
  std::vector<double> stages[7];
  std::vector<double> trial;
  std::vector<double> trial_gradient;
  std::vector<double> trial_hessian;

  void allocate(const int dimension_input)
  {
    dimension = dimension_input;
    state_size = dimension * dimension + dimension + 1;
    gradient.assign(dimension, 0.0);
    hessian.assign(static_cast<size_t>(dimension) * dimension, 0.0);
    derivative.assign(state_size, 0.0);
    for (auto& stage : stages) {
      stage.assign(state_size, 0.0);
    }
    trial.assign(state_size, 0.0);
    trial_gradient.assign(dimension, 0.0);
    trial_hessian.assign(static_cast<size_t>(dimension) * dimension, 0.0);
  }
};

void evaluate_derivative(
  const double hbar,
  const double reference_potential,
  const int dimension,
  const std::vector<double>& gradient,
  const std::vector<double>& hessian,
  const double potential_energy,
  const std::vector<double>& state,
  std::vector<double>& derivative)
{
  const size_t dd = static_cast<size_t>(dimension) * dimension;
  const double* width = state.data();
  double* width_derivative = derivative.data();
  double* centre_derivative = derivative.data() + dd;

  double trace = 0.0;
  for (int k = 0; k < dimension; ++k) {
    for (int m = 0; m < dimension; ++m) {
      trace += hessian[k + static_cast<size_t>(dimension) * m] *
               width[m + static_cast<size_t>(dimension) * k];
    }
  }
  derivative.back() = -2.0 * (potential_energy - reference_potential) - trace;

  // du/dtau = hbar^2 I - u H_sub u, computed as u (H_sub u)
  for (int k = 0; k < dimension; ++k) {
    for (int n = 0; n < dimension; ++n) {
      double value = 0.0;
      for (int m = 0; m < dimension; ++m) {
        double column_sum = 0.0;
        for (int l = 0; l < dimension; ++l) {
          column_sum += hessian[m + static_cast<size_t>(dimension) * l] *
                        width[l + static_cast<size_t>(dimension) * n];
        }
        value += width[m + static_cast<size_t>(dimension) * k] * column_sum;
      }
      width_derivative[k + static_cast<size_t>(dimension) * n] =
        (k == n ? hbar * hbar : 0.0) - value;
    }
  }

  for (int k = 0; k < dimension; ++k) {
    double value = 0.0;
    for (int m = 0; m < dimension; ++m) {
      value += width[m + static_cast<size_t>(dimension) * k] * gradient[m];
    }
    centre_derivative[k] = -value;
  }
}

void symmetrize(const int dimension, std::vector<double>& matrix)
{
  for (int column = 0; column < dimension; ++column) {
    for (int row = column + 1; row < dimension; ++row) {
      const double value = 0.5 * (matrix[row + static_cast<size_t>(dimension) * column] +
                                  matrix[column + static_cast<size_t>(dimension) * row]);
      matrix[row + static_cast<size_t>(dimension) * column] = value;
      matrix[column + static_cast<size_t>(dimension) * row] = value;
    }
  }
}

double state_error(
  const int dimension,
  const std::vector<double>& fifth,
  const std::vector<double>& fourth,
  const double relative_tolerance,
  const double absolute_tolerance)
{
  double sum = 0.0;
  for (int index = 0; index < dimension * dimension + dimension + 1; ++index) {
    const double scale =
      absolute_tolerance +
      relative_tolerance * std::max(std::fabs(fifth[index]), std::fabs(fourth[index]));
    const double difference = (fifth[index] - fourth[index]) / scale;
    sum += difference * difference;
  }
  return std::sqrt(sum / static_cast<double>(dimension * dimension + dimension + 1));
}

bool propagate_packet(
  const lsc_tga::Options& options,
  SubspaceEvaluator& evaluator,
  const double hbar,
  const double beta,
  const double reference_potential,
  const std::vector<double>& initial_centre,
  Workspace& workspace,
  PacketState& packet)
{
  const int dimension = evaluator.dimension;
  const size_t dd = static_cast<size_t>(dimension) * dimension;
  const int state_size = workspace.state_size;
  const double tau_end = 0.5 * beta;
  const double absolute_tolerance = options.absolute_tolerance_scale * hbar * hbar;

  std::fill(workspace.derivative.begin(), workspace.derivative.end(), 0.0);
  std::fill(workspace.trial.begin(), workspace.trial.end(), 0.0);
  std::fill(workspace.stages[0].begin(), workspace.stages[0].end(), 0.0);
  for (auto& stage : workspace.stages) {
    std::fill(stage.begin(), stage.end(), 0.0);
  }

  std::vector<double> state(state_size, 0.0);
  for (int k = 0; k < dimension; ++k) {
    state[dd + k] = initial_centre[k];
  }
  state.back() = 0.0;
  std::fill(state.begin(), state.begin() + dd, 0.0);

  double tau = 0.0;
  double step = tau_end / 32.0;
  int accepted_steps = 0;
  int attempts = 0;
  bool first = true;
  std::vector<double>& current_derivative = workspace.stages[0];

  while (tau < tau_end * (1.0 - 1.0e-14)) {
    if (attempts >= options.maximum_steps) {
      return false;
    }
    if (tau + step > tau_end) {
      step = tau_end - tau;
    }
    if (step <= 0.0) {
      break;
    }
    ++attempts;

    if (first) {
      if (!evaluator.evaluate(
            std::vector<double>(state.begin() + dd, state.begin() + dd + dimension),
            workspace.gradient,
            workspace.hessian)) {
        return false;
      }
      evaluate_derivative(
        hbar,
        reference_potential,
        dimension,
        workspace.gradient,
        workspace.hessian,
        evaluator.potential_energy,
        state,
        current_derivative);
      first = false;
    }

    bool stage_failed = false;
    for (int stage_index = 1; stage_index <= 6; ++stage_index) {
      std::fill(workspace.stages[stage_index].begin(), workspace.stages[stage_index].end(), 0.0);
      for (int index = 0; index < state_size; ++index) {
        double increment = 0.0;
        for (int previous = 0; previous < stage_index; ++previous) {
          increment += DOPRI_A[stage_index][previous] * workspace.stages[previous][index];
        }
        workspace.stages[stage_index][index] = state[index] + step * increment;
      }
      std::vector<double> centre(
        workspace.stages[stage_index].begin() + dd,
        workspace.stages[stage_index].begin() + dd + dimension);
      if (!evaluator.evaluate(centre, workspace.trial_gradient, workspace.trial_hessian)) {
        return false;
      }
      evaluate_derivative(
        hbar,
        reference_potential,
        dimension,
        workspace.trial_gradient,
        workspace.trial_hessian,
        evaluator.potential_energy,
        workspace.stages[stage_index],
        workspace.derivative);
      workspace.stages[stage_index].swap(workspace.derivative);
    }

    // Fifth-order solution.
    std::fill(workspace.trial.begin(), workspace.trial.end(), 0.0);
    for (int index = 0; index < state_size; ++index) {
      double increment = 0.0;
      for (int stage_index = 0; stage_index < 6; ++stage_index) {
        increment += DOPRI_A[6][stage_index] * workspace.stages[stage_index][index];
      }
      workspace.trial[index] = state[index] + step * increment;
    }
    // The last stage equals the derivative at the fifth-order point (FSAL).

    std::vector<double> fourth(state_size, 0.0);
    for (int index = 0; index < state_size; ++index) {
      double increment = 0.0;
      for (int stage_index = 0; stage_index < 7; ++stage_index) {
        increment += DOPRI_B4[stage_index] * workspace.stages[stage_index][index];
      }
      fourth[index] = state[index] + step * increment;
    }
    symmetrize(dimension, workspace.trial);
    const double error = state_error(
      dimension, workspace.trial, fourth, options.relative_tolerance, absolute_tolerance);

    if (!(error <= 1.0) || !std::isfinite(error)) {
      stage_failed = true;
    }
    if (stage_failed) {
      step *= 0.5;
      if (step < 1.0e-14 * tau_end) {
        return false;
      }
      continue;
    }

    for (int index = 0; index < state_size; ++index) {
      state[index] = workspace.trial[index];
    }
    tau += step;
    ++accepted_steps;
    current_derivative = workspace.stages[6];
    first = false;

    double factor = error > 0.0 ? 0.9 * std::pow(1.0 / error, 0.2) : 2.0;
    factor = std::min(2.0, std::max(0.2, factor));
    step *= factor;
    if (step > tau_end) {
      step = tau_end;
    }
  }

  packet.width_inverse.assign(state.begin(), state.begin() + dd);
  packet.centre.assign(state.begin() + dd, state.begin() + dd + dimension);
  packet.ode_steps = accepted_steps;

  // Cholesky factorization u = L L^T and log norm.
  std::vector<double> cholesky(dd, 0.0);
  for (int column = 0; column < dimension; ++column) {
    double diagonal = packet.width_inverse[column + static_cast<size_t>(dimension) * column];
    for (int k = 0; k < column; ++k) {
      const double value = cholesky[column + static_cast<size_t>(dimension) * k];
      diagonal -= value * value;
    }
    if (!(diagonal > 0.0) || !std::isfinite(diagonal)) {
      return false;
    }
    cholesky[column + static_cast<size_t>(dimension) * column] = std::sqrt(diagonal);
    for (int row = column + 1; row < dimension; ++row) {
      double value = packet.width_inverse[row + static_cast<size_t>(dimension) * column];
      for (int k = 0; k < column; ++k) {
        value -= cholesky[row + static_cast<size_t>(dimension) * k] *
                 cholesky[column + static_cast<size_t>(dimension) * k];
      }
      cholesky[row + static_cast<size_t>(dimension) * column] =
        value / cholesky[column + static_cast<size_t>(dimension) * column];
    }
  }
  packet.log_norm = state.back() - 0.5 * dimension * std::log(4.0 * PI);
  for (int k = 0; k < dimension; ++k) {
    packet.log_norm -= std::log(cholesky[k + static_cast<size_t>(dimension) * k]);
  }
  (void)current_derivative;
  return true;
}

std::vector<double> parse_axis_mask(const std::string& active_axes)
{
  std::vector<double> mask(3, 0.0);
  for (char axis : active_axes) {
    if (axis == 'x') {
      mask[0] = 1.0;
    } else if (axis == 'y') {
      mask[1] = 1.0;
    } else if (axis == 'z') {
      mask[2] = 1.0;
    }
  }
  return mask;
}

void build_active_subspace(
  const int number_of_atoms,
  const std::vector<double>& mass,
  const std::vector<Group>& group,
  const int fixed_group,
  const int fixed_grouping_method,
  const std::vector<double>& axis_mask,
  const std::vector<int>& active_atoms,
  std::vector<double>& basis)
{
  std::vector<bool> atom_active(number_of_atoms, false);
  if (active_atoms.empty()) {
    std::fill(atom_active.begin(), atom_active.end(), true);
  } else {
    for (int atom : active_atoms) {
      atom_active[atom] = true;
    }
  }

  std::vector<bool> atom_fixed(number_of_atoms, false);
  if (fixed_group >= 0 && fixed_grouping_method < static_cast<int>(group.size())) {
    const Group& fixed = group[fixed_grouping_method];
    for (int index = 0; index < number_of_atoms; ++index) {
      atom_fixed[index] = fixed.cpu_label[index] == fixed_group;
    }
  }

  bool any_fixed = false;
  for (int index = 0; index < number_of_atoms; ++index) {
    any_fixed = any_fixed || atom_fixed[index];
  }

  const int rows = 3 * number_of_atoms;
  std::vector<std::vector<double>> candidates;
  candidates.reserve(static_cast<size_t>(number_of_atoms) * 3);
  for (int axis = 0; axis < 3; ++axis) {
    if (axis_mask[axis] == 0.0) {
      continue;
    }
    std::vector<double> translation(rows, 0.0);
    if (!any_fixed && std::count(atom_active.begin(), atom_active.end(), true) == number_of_atoms) {
      for (int index = 0; index < number_of_atoms; ++index) {
        translation[index + axis * number_of_atoms] = std::sqrt(mass[index]);
      }
      double norm = 0.0;
      for (double value : translation) {
        norm += value * value;
      }
      norm = std::sqrt(norm);
      if (norm > 0.0) {
        for (double& value : translation) {
          value /= norm;
        }
      }
    }
    for (int index = 0; index < number_of_atoms; ++index) {
      if (atom_fixed[index] || !atom_active[index]) {
        continue;
      }
      std::vector<double> unit(rows, 0.0);
      unit[index + axis * number_of_atoms] = 1.0;
      const double component = translation[index + axis * number_of_atoms];
      for (int row = 0; row < rows; ++row) {
        unit[row] -= component * translation[row];
      }
      candidates.push_back(unit);
    }
  }

  std::vector<std::vector<double>> orthonormal;
  for (auto& candidate : candidates) {
    for (const auto& basis_vector : orthonormal) {
      double projection = 0.0;
      for (int row = 0; row < rows; ++row) {
        projection += basis_vector[row] * candidate[row];
      }
      for (int row = 0; row < rows; ++row) {
        candidate[row] -= projection * basis_vector[row];
      }
    }
    double norm = 0.0;
    for (double value : candidate) {
      norm += value * value;
    }
    norm = std::sqrt(norm);
    if (norm > 1.0e-10) {
      for (double& value : candidate) {
        value /= norm;
      }
      orthonormal.push_back(candidate);
    }
  }

  basis.assign(static_cast<size_t>(rows) * orthonormal.size(), 0.0);
  for (size_t column = 0; column < orthonormal.size(); ++column) {
    for (int row = 0; row < rows; ++row) {
      basis[row + static_cast<size_t>(rows) * column] = orthonormal[column][row];
    }
  }
}

} // namespace

namespace lsc_tga
{

bool sample_origins(
  const Options& options,
  const std::string& potential_filename,
  bool dftd3_enabled,
  const std::vector<Group>& group,
  int fixed_group,
  int fixed_grouping_method,
  const std::string& active_axes,
  const std::vector<int>& active_atoms,
  Force& force,
  Box& box,
  Atom& atom,
  const std::vector<double>& reference_position,
  const std::vector<double>& mass,
  int count,
  std::vector<SampledOrigin>& origins,
  std::vector<Packet>& packets,
  std::string& error)
{
  error.clear();
  origins.clear();
  packets.clear();

  const int number_of_atoms = atom.number_of_atoms;
  const int rows = 3 * number_of_atoms;
  if (
    number_of_atoms <= 0 || static_cast<int>(mass.size()) != number_of_atoms ||
    static_cast<int>(reference_position.size()) != rows) {
    error = "TGA received inconsistent atom, mass, or reference position arrays.";
    return false;
  }
  if (dftd3_enabled) {
    error = "sampling tga does not support the DFT-D3 dispersion correction.";
    return false;
  }
  if (potential_filename.empty()) {
    error = "sampling tga could not locate the potential file.";
    return false;
  }
  if (!(options.temperature_K > 0.0)) {
    error = "sampling tga requires a positive temperature.";
    return false;
  }
  if (
    !(options.relative_tolerance > 0.0) || !(options.absolute_tolerance_scale > 0.0) ||
    options.maximum_steps <= 0 || options.q0_metropolis_steps < 0 ||
    !(options.q0_proposal_scale > 0.0)) {
    error = "sampling tga received invalid solver or Metropolis settings.";
    return false;
  }
  if (count <= 0) {
    error = "sampling tga requires a positive origin count.";
    return false;
  }
  if (count != 1) {
    error = "sampling tga currently supports replicas 1 only.";
    return false;
  }
  for (int index : active_atoms) {
    if (index < 0 || index >= number_of_atoms) {
      error = "active_atoms contains an out-of-range atom index.";
      return false;
    }
  }

  const std::vector<double> axis_mask = parse_axis_mask(active_axes);
  std::vector<double> basis;
  build_active_subspace(
    number_of_atoms,
    mass,
    group,
    fixed_group,
    fixed_grouping_method,
    axis_mask,
    active_atoms,
    basis);
  const int dimension = static_cast<int>(basis.size()) / rows;
  if (dimension <= 0) {
    error = "sampling tga found no active degrees of freedom.";
    return false;
  }

  std::vector<double> basis_over_sqrt_mass(static_cast<size_t>(rows) * dimension, 0.0);
  for (int column = 0; column < dimension; ++column) {
    for (int row = 0; row < rows; ++row) {
      basis_over_sqrt_mass[row + static_cast<size_t>(rows) * column] =
        basis[row + static_cast<size_t>(rows) * column] / std::sqrt(mass[row % number_of_atoms]);
    }
  }

  SubspaceEvaluator evaluator;
  evaluator.number_of_atoms = number_of_atoms;
  evaluator.dimension = dimension;
  evaluator.basis_over_sqrt_mass = basis_over_sqrt_mass;
  evaluator.reference_position = reference_position;
  evaluator.position_workspace.assign(rows, 0.0);
  evaluator.force = &force;
  evaluator.box = &box;
  evaluator.atom = &atom;
  NEP_Hessian_Model model;
  if (
    force.get_number_of_potentials() != 1 || !dynamic_cast<NEP*>(&force.get_potential(0)) ||
    force.get_potential(0).nep_model_type != 0 || force.get_potential(0).ilp_flag != 0) {
    error = "sampling tga requires one ordinary single-GPU NEP energy model.";
    return false;
  }
  model.initialize(potential_filename.c_str());
  evaluator.model = &model;

  const double beta = 1.0 / (K_B * options.temperature_K);
  const double hbar = HBAR;

  Workspace workspace;
  workspace.allocate(dimension);

  // Reference Hessian at y = 0 for the harmonic proposal.
  std::vector<double> reference_gradient(dimension, 0.0);
  std::vector<double> reference_hessian(static_cast<size_t>(dimension) * dimension, 0.0);
  std::vector<double> zero_centre(dimension, 0.0);
  if (!evaluator.evaluate(zero_centre, reference_gradient, reference_hessian)) {
    error =
      evaluator.error.empty() ? "TGA failed to evaluate the reference Hessian." : evaluator.error;
    return false;
  }
  const double reference_potential = evaluator.potential_energy;
  symmetrize(dimension, reference_hessian);
  std::vector<double> eigenvalues(dimension, 0.0);
  std::vector<double> eigenvectors(static_cast<size_t>(dimension) * dimension, 0.0);
  eigenvectors_symmetric_Jacobi(
    dimension, reference_hessian.data(), eigenvalues.data(), eigenvectors.data());
  for (int k = 0; k < dimension; ++k) {
    if (!(eigenvalues[k] > 0.0)) {
      error = "sampling tga requires a positive-definite reference Hessian; minimize first.";
      return false;
    }
  }
  std::vector<double> proposal_sigma(dimension, 0.0);
  for (int k = 0; k < dimension; ++k) {
    const double omega = std::sqrt(eigenvalues[k]);
    const double half = 0.5 * beta * hbar * omega;
    proposal_sigma[k] =
      options.q0_proposal_scale * std::sqrt(hbar / (2.0 * omega * std::tanh(half)));
  }

  std::mt19937_64 rng(options.seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);

  const auto log_proposal = [&](const std::vector<double>& y) {
    double value = 0.0;
    for (int k = 0; k < dimension; ++k) {
      double coordinate = 0.0;
      for (int row = 0; row < dimension; ++row) {
        coordinate += eigenvectors[row + static_cast<size_t>(dimension) * k] * y[row];
      }
      value -= 0.5 * coordinate * coordinate / (proposal_sigma[k] * proposal_sigma[k]);
    }
    return value;
  };

  const auto propose = [&]() {
    std::vector<double> y(dimension, 0.0);
    for (int k = 0; k < dimension; ++k) {
      const double coordinate = proposal_sigma[k] * normal(rng);
      for (int row = 0; row < dimension; ++row) {
        y[row] += eigenvectors[row + static_cast<size_t>(dimension) * k] * coordinate;
      }
    }
    return y;
  };

  std::vector<double> current = propose();
  PacketState current_packet;
  if (!propagate_packet(
        options, evaluator, hbar, beta, reference_potential, current, workspace, current_packet)) {
    error = "TGA propagation failed (maximum steps exceeded or non-positive width).";
    return false;
  }
  double current_log_target = current_packet.log_norm - log_proposal(current);
  int accepts = 0;

  for (int step = 0; step < options.q0_metropolis_steps; ++step) {
    std::vector<double> candidate = propose();
    PacketState candidate_packet;
    if (!propagate_packet(
          options,
          evaluator,
          hbar,
          beta,
          reference_potential,
          candidate,
          workspace,
          candidate_packet)) {
      error = "TGA propagation failed during Metropolis sampling.";
      return false;
    }
    const double candidate_log_target = candidate_packet.log_norm - log_proposal(candidate);
    if (std::log(uniform(rng)) < candidate_log_target - current_log_target) {
      current = candidate;
      current_packet = candidate_packet;
      current_log_target = candidate_log_target;
      ++accepts;
    }
  }

  origins.resize(1);
  packets.resize(1);
  {
    PacketState& packet_state = current_packet;
    std::vector<double> cholesky(static_cast<size_t>(dimension) * dimension, 0.0);
    for (int column = 0; column < dimension; ++column) {
      double diagonal =
        packet_state.width_inverse[column + static_cast<size_t>(dimension) * column];
      for (int k = 0; k < column; ++k) {
        const double value = cholesky[column + static_cast<size_t>(dimension) * k];
        diagonal -= value * value;
      }
      cholesky[column + static_cast<size_t>(dimension) * column] = std::sqrt(diagonal);
      for (int row = column + 1; row < dimension; ++row) {
        double value = packet_state.width_inverse[row + static_cast<size_t>(dimension) * column];
        for (int k = 0; k < column; ++k) {
          value -= cholesky[row + static_cast<size_t>(dimension) * k] *
                   cholesky[column + static_cast<size_t>(dimension) * k];
        }
        cholesky[row + static_cast<size_t>(dimension) * column] =
          value / cholesky[column + static_cast<size_t>(dimension) * column];
      }
    }

    std::vector<double> y_sampled(dimension, 0.0);
    std::vector<double> momentum(dimension, 0.0);
    std::vector<double> noise(dimension);
    for (double& component : noise)
      component = normal(rng);
    for (int k = 0; k < dimension; ++k) {
      double value = 0.0;
      for (int row = 0; row < dimension; ++row) {
        value += cholesky[k + static_cast<size_t>(dimension) * row] * noise[row];
      }
      y_sampled[k] = packet_state.centre[k] + value / std::sqrt(2.0);
    }
    std::vector<double> eta(dimension, 0.0);
    for (int k = 0; k < dimension; ++k) {
      eta[k] = normal(rng);
    }
    for (int k = dimension - 1; k >= 0; --k) {
      double value = eta[k];
      for (int m = k + 1; m < dimension; ++m) {
        value -= cholesky[m + static_cast<size_t>(dimension) * k] * momentum[m];
      }
      momentum[k] = value / cholesky[k + static_cast<size_t>(dimension) * k];
    }
    for (int k = 0; k < dimension; ++k) {
      momentum[k] *= hbar / std::sqrt(2.0);
    }

    SampledOrigin& origin = origins[0];
    origin.position.assign(rows, 0.0);
    origin.velocity.assign(rows, 0.0);
    for (int row = 0; row < rows; ++row) {
      for (int column = 0; column < dimension; ++column) {
        origin.position[row] +=
          basis_over_sqrt_mass[row + static_cast<size_t>(rows) * column] * y_sampled[column];
        origin.velocity[row] +=
          basis_over_sqrt_mass[row + static_cast<size_t>(rows) * column] * momentum[column];
      }
      origin.position[row] += reference_position[row];
    }
    origin.log_weight = 0.0;
    origin.final_width_trace = 0.0;
    for (int k = 0; k < dimension; ++k) {
      origin.final_width_trace +=
        packet_state.width_inverse[k + static_cast<size_t>(dimension) * k];
    }
    origin.final_log_norm2 = packet_state.log_norm;
    origin.ode_steps = packet_state.ode_steps;
    origin.q0_accepts = accepts;

    Packet& packet = packets[0];
    packet.dimension = dimension;
    packet.number_of_atoms = number_of_atoms;
    packet.basis = basis;
    packet.width_inverse = packet_state.width_inverse;
    packet.width_cholesky = cholesky;
    packet.centre = packet_state.centre;
    packet.position = origin.position;
    packet.velocity = origin.velocity;
    packet.momentum_subspace = momentum;
    packet.log_norm = packet_state.log_norm;
    if (!evaluator.evaluate(y_sampled, packet.gradient, packet.stiffness)) {
      error = evaluator.error;
      return false;
    }
  }

  // Restore the reference geometry and refresh the force-owned caches.
  atom.position_per_atom.copy_from_host(reference_position.data());
  std::vector<Group> empty_groups;
  force.compute(
    box,
    atom.position_per_atom,
    atom.type,
    empty_groups,
    atom.potential_per_atom,
    atom.force_per_atom,
    atom.virial_per_atom);
  atom.cpu_position_per_atom = reference_position;

  return true;
}

} // namespace lsc_tga
