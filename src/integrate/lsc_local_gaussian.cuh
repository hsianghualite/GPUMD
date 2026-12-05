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

/* Codex: local Gaussian and local harmonic momentum sampling for LSC-IVR. */

#pragma once
#include <string>
#include <vector>

class Atom;
class Box;
class Force;

namespace lsc_local_gaussian
{
std::vector<double> sample(
  bool harmonic,
  bool kinetic_cubic,
  double temperature,
  int seed,
  const std::string& potential_file,
  bool dispersion,
  Force& force,
  Box& box,
  Atom& atom);
}
