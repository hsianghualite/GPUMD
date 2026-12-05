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

/* Codex: independent-walker full-atom OPIG sampling for LSC-IVR. */

#pragma once
#include "lsc_opig.cuh"
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;

namespace lsc_opig_full
{
using FullMatrix = std::vector<double>;

void sample_momentum(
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
  std::vector<double>& velocity);
} // namespace lsc_opig_full
