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
Linearized Semiclassical Initial Value Representation (LSC-IVR) ensemble.

This ensemble inherits from Ensemble_QCT and reuses its Wigner sampling
machinery.  The key difference is that LSC-IVR allows periodic boundary
conditions (PBC), making it suitable for condensed-phase systems.

The constructor transforms the user's "lsc_ivr" ensemble specification
into the equivalent "qct wigner temperature T ..." specification, so that
all parsing and Wigner-sampling code in Ensemble_QCT is reused without
duplication.

  User input:     ensemble lsc_ivr T [key=value ...]
  Transformed to:  ensemble qct wigner temperature T [key=value ...]

Major contributors:
  Codex: optional "sampling tga" initial conditions (thermal Gaussian packet
         sampling with the analytic NEP Hessian, see integrate/lsc_tga.cu).
------------------------------------------------------------------------------*/

#include "ensemble_lsc_ivr.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <string>
#include <vector>

static bool sampling_tga(const std::vector<std::string>& tokens)
{
  if (tokens.size() < 3 || (tokens.size() - 3) % 2)
    PRINT_INPUT_ERROR("Expected lsc_ivr T [keyword value ...].");
  bool found = false, tga = false;
  for (size_t key = 3; key < tokens.size(); key += 2) {
    if (tokens[key] != "sampling")
      continue;
    if (found || (tokens[key + 1] != "tga" && tokens[key + 1] != "wigner"))
      PRINT_INPUT_ERROR("Specify sampling wigner or tga once.");
    found = true;
    tga = tokens[key + 1] == "tga";
  }
  return tga;
}

Ensemble_LSC_IVR::Ensemble_LSC_IVR(
  const std::vector<std::string>& tokens,
  const std::string& potential_filename,
  const bool dftd3_enabled)
  : Ensemble_QCT(
      [&tokens]() {
        // Transform: ensemble lsc_ivr T [key=value ...]
        // Into:       ensemble qct wigner temperature T [key=value ...]
        std::vector<std::string> transformed;
        transformed.reserve(tokens.size() + 2);
        transformed.push_back(tokens[0]);
        transformed.push_back("qct");
        transformed.push_back("wigner");
        transformed.push_back("temperature");
        const bool tga = sampling_tga(tokens);
        transformed.push_back(tokens[2]);
        if (tga)
          transformed.insert(transformed.end(), {"anharmonic_reweighting", "no"});
        for (size_t key = 3; key < tokens.size(); key += 2) {
          if (tokens[key] == "sampling" || (tga && tokens[key] != "seed"))
            continue;
          transformed.insert(transformed.end(), {tokens[key], tokens[key + 1]});
        }
        return transformed;
      }(),
      potential_filename,
      dftd3_enabled)
{
  // The base class constructor has already parsed everything as
  // "qct wigner temperature T ..." and set up Wigner sampling.
  type = EnsembleType::LSC_IVR;
  tga_ = sampling_tga(tokens);
  if (tga_) {
    options_.temperature_K = get_sample_temperature();
    potential_file_ = potential_filename;
    dispersion_ = dftd3_enabled;
    std::set<std::string> seen;
    for (size_t index = 3; index < tokens.size(); index += 2) {
      const auto& key = tokens[index];
      const auto& value = tokens[index + 1];
      if (!seen.insert(key).second)
        PRINT_INPUT_ERROR("Duplicate TGA option.");
      if (key == "sampling")
        continue;
      if (key == "seed")
        options_.seed = get_int_from_token(value, __FILE__, __LINE__);
      else if (key == "replicas" && value == "1")
        continue;
      else if (key == "anharmonic_reweighting" && value == "no")
        continue;
      else if (key == "active_axes") {
        axes_ = value;
        if (
          axes_.empty() || axes_.find_first_not_of("xyz") != std::string::npos ||
          std::set<char>(axes_.begin(), axes_.end()).size() != axes_.size())
          PRINT_INPUT_ERROR("Invalid TGA active_axes.");
      } else if (key == "active_atoms") {
        size_t start = 0;
        while (true) {
          const size_t end = value.find(',', start);
          const int atom = get_int_from_token(value.substr(start, end - start), __FILE__, __LINE__);
          if (
            atom < 0 ||
            std::find(active_atoms_.begin(), active_atoms_.end(), atom) != active_atoms_.end())
            PRINT_INPUT_ERROR("Invalid TGA active_atoms list.");
          active_atoms_.push_back(atom);
          if (end == std::string::npos)
            break;
          start = end + 1;
        }
      } else if (key == "ode_rtol")
        options_.relative_tolerance = get_double_from_token(value, __FILE__, __LINE__);
      else if (key == "ode_atol_scale")
        options_.absolute_tolerance_scale = get_double_from_token(value, __FILE__, __LINE__);
      else if (key == "tga_mh_steps")
        options_.q0_metropolis_steps = get_int_from_token(value, __FILE__, __LINE__);
      else if (key == "tga_max_steps")
        options_.maximum_steps = get_int_from_token(value, __FILE__, __LINE__);
      else if (key == "tga_proposal_scale")
        options_.q0_proposal_scale = get_double_from_token(value, __FILE__, __LINE__);
      else
        PRINT_INPUT_ERROR(
          ("Unsupported sampling tga option or value: " + key + " " + value).c_str());
    }
    printf("    TGA packet sampling with the analytic NEP Hessian.\n");
    return;
  }

  printf("Use LSC-IVR ensemble for this run.\n");
  printf("    LSC-IVR uses Wigner quantum-corrected initial conditions.\n");
  printf("    Periodic boundary conditions are supported for condensed-phase systems.\n");
}

void Ensemble_LSC_IVR::initialize_before_run(
  Atom& atom, Box& box, std::vector<Group>& group, GPU_Vector<double>& thermo, Force& force)
{
  // For LSC-IVR, we allow periodic boundary conditions when replicas=1.
  // The base QCT class rejects PBC only when replicas>1 (batch mode),
  // so for the typical LSC-IVR case (replicas=1, PBC), no special
  // handling is needed — the base class PBC check passes naturally.
  periodic_system_ = box.pbc_x || box.pbc_y || box.pbc_z;
  if (tga_) {
    if (sampled_)
      return;
    std::vector<lsc_tga::SampledOrigin> origins;
    std::vector<lsc_tga::Packet> packets;
    std::string error;
    atom.position_per_atom.copy_to_host(atom.cpu_position_per_atom.data());
    if (!lsc_tga::sample_origins(
          options_,
          potential_file_,
          dispersion_,
          group,
          fixed_group,
          fixed_grouping_method,
          axes_,
          active_atoms_,
          force,
          box,
          atom,
          atom.cpu_position_per_atom,
          atom.cpu_mass,
          1,
          origins,
          packets,
          error))
      PRINT_INPUT_ERROR(error.c_str());
    const auto& packet = packets.front();
    std::ofstream output("lsc_tga_packet.out");
    output << std::setprecision(17) << "# LSC_TGA_PACKET v1\n"
           << "dimension " << packet.dimension << "\nmh_accepts " << origins.front().q0_accepts
           << "\nlog_norm " << packet.log_norm << '\n';
    auto write = [&](const char* name, const std::vector<double>& values) {
      output << name;
      for (double value : values)
        output << ' ' << value;
      output << '\n';
    };
    write("basis", packet.basis);
    write("centre", packet.centre);
    write("width", packet.width_inverse);
    write("momentum", packet.momentum_subspace);
    write("gradient", packet.gradient);
    write("stiffness", packet.stiffness);
    output.close();
    if (!output)
      PRINT_INPUT_ERROR("Failed writing lsc_tga_packet.out.");
    initialize_external_phase_point(
      atom, box, group, thermo, origins.front().position, origins.front().velocity, 0.0);
    sampled_ = true;
    return;
  }

  Ensemble_QCT::initialize_before_run(atom, box, group, thermo, force);

  if (periodic_system_) {
    printf("    LSC-IVR initialized with periodic boundary conditions.\n");
  }
}
