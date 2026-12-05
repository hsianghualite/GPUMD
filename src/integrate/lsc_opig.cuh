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

/* Codex: low-dimensional OPIG initial conditions from direct open-bridge MC. */

#pragma once
#include <cstdint>
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;

namespace lsc_opig
{
struct Options {
  int slices = 32;
  int equilibration = 256;
  int samples = 1024;
  int blocks = 8;
  int walkers = 0;
  int thin = 2;
  int leapfrog = 4;
  double step_size = 0.25;
  double max_cp_rel_se = 0.06;
  double ridge = 0.0;
  std::string kernel = "hmc";
  std::string com_ensemble = "none";
  std::uint64_t seed = 1;
};

void sample_momentum(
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
  std::vector<double>& velocity);
} // namespace lsc_opig
