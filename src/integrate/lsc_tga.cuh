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
Thermal Gaussian Approximation (TGA) initial conditions for LSC-IVR.

For each packet centre q0 the inverse-width matrix u (symmetric positive
definite, u = G^{-1} with G the width matrix), the centre q and the log
amplitude phi evolve in imaginary time from tau = 0 to beta/2 as

    du/dtau = hbar^2 M^{-1} - u V''(q) u
    dq/dtau = -u V'(q)
    dphi/dtau = -2 [V(q) - V(q_ref)] - tr(V''(q) u)

with u(0) = 0, q(0) = q0 and phi(0) = 0.  The squared packet norm is

    w(q0) = exp(phi) / ((4 pi)^(D/2) sqrt(det u)).

The equations are integrated in a mass-weighted orthonormal active subspace
y = E^T M^{1/2} (q - q_ref) with E^T E = I.  In that basis the mass matrix
is the identity and the equations are covariant under orthogonal rotations;
for D = 1 they reduce to du/dtau = hbar^2/m - V'' u^2.  The equations are
exact for the free particle and the harmonic oscillator. The
right-hand side is regular at u = 0 (du/dtau = hbar^2 I), so no analytic
first step is needed; the only singularity is in w(q0) as tau -> 0, which is
never evaluated because the integration stops at beta/2 where u is positive
definite.

The active subspace is spanned by the requested Cartesian axes of the
requested atoms, with atoms in the fixed group removed.  When no atom is
fixed, the mass-weighted rigid translations along the active axes are
projected out, so a free molecule or cell has the correct internal
dimension.  The remaining basis is orthonormalized, so the projected
subspace Hessian H = E^T M^{-1/2} V'' M^{-1/2} E is symmetric.

A phase point is drawn from the packet with

    y ~ N(q, u/2),   p_sub ~ N(0, hbar^2 u^{-1} / 2),

so its momentum precision matrix is A = 2u/hbar^2 and its classical
velocity is v = M^{-1/2} E p_sub.  Packet centres are importance sampled
from w(q0) by independence Metropolis-Hastings with a harmonic Gaussian
proposal built from the reference Hessian; every accepted origin carries
log weight zero and the sampled density is the TGA density.

This is a closure for the diagonal density and for the Kubo insertion.  It
is exact for the free particle, reproduces the harmonic partition function,
and is not an exact anharmonic Wigner transform.

Every Runge-Kutta stage evaluates the potential, its gradient and its
Hessian in the active subspace with the analytic NEP Hessian.  This is the
only supported backend: a single ordinary single-GPU NEP energy model is
required, and GPUMD never falls back to finite differences.  The cost scales
with the number of ODE steps times the Hessian cost, not with the number of
atoms alone.  TGA is intended for fixed-origin sampling of modest cells, not
for on-the-fly use inside MD.
------------------------------------------------------------------------------*/

#pragma once
#include <cstdint>
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;

namespace lsc_tga
{

struct Options {
  double temperature_K = 300.0;
  double relative_tolerance = 1.0e-5; // matches the mixed-precision NEP noise floor
  double absolute_tolerance_scale = 1.0e-7;
  int maximum_steps = 100000;
  int q0_metropolis_steps = 64;
  double q0_proposal_scale = 1.15; // widens the harmonic packet width for q0
  std::uint64_t seed = 1;
};

struct SampledOrigin {
  std::vector<double> position; // (3N,) SoA, angstrom
  std::vector<double> velocity; // (3N,) SoA, natural time units
  double log_weight = 0.0;      // always zero: centres are importance sampled
  double final_width_trace = 0.0;
  double final_log_norm2 = 0.0;
  int ode_steps = 0;
  int q0_accepts = 0;
};

struct Packet {
  int dimension = 0;
  int number_of_atoms = 0;
  std::vector<double> basis;             // (3N, D) column-major, mass-weighted orthonormal
  std::vector<double> width_inverse;     // (D, D) column-major, u(beta/2)
  std::vector<double> width_cholesky;    // (D, D) column-major lower, u = L L^T
  std::vector<double> centre;            // (D,) mass-weighted packet centre q(beta/2)
  std::vector<double> position;          // (3N,) SoA, angstrom, sampled phase point
  std::vector<double> velocity;          // (3N,) SoA, natural time units
  std::vector<double> momentum_subspace; // (D,) mass-weighted momentum
  std::vector<double> gradient, stiffness;
  double log_norm = 0.0;
};

// Samples `count` TGA phase points from the reference structure with the
// analytic NEP Hessian.  Returns false and fills `error` on failure.  On
// return atom positions are restored to the reference structure; the caller
// writes the sampled origins into the atom.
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
  std::string& error);

} // namespace lsc_tga
