/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    Codex: Fixed-origin LSC-IVR total energy current output.
*/
#include "compute_heat.cuh"
#include "dump_lsc_current.cuh"
#include "integrate/ensemble_lsc_ivr.cuh"
#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <cmath>

static __global__ void sum_current(int count, const double* atomic, double* total)
{
  __shared__ double partial[256];
  double value = 0.0;
  for (int atom = threadIdx.x; atom < count; atom += blockDim.x) {
    value += atomic[blockIdx.x * count + atom];
  }
  partial[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      partial[threadIdx.x] += partial[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    total[blockIdx.x] = partial[0];
  }
}

Dump_LSC_Current::Dump_LSC_Current(const std::vector<std::string>& tokens)
{
  action_name = "dump_lsc_current";
  if (tokens.size() != 2 || !is_valid_int(tokens[1], &interval_) || interval_ <= 0) {
    PRINT_INPUT_ERROR("dump_lsc_current requires one positive sampling interval in steps.");
  }
}

void Dump_LSC_Current::pre_run(
  int, double time_step, Integrate& integrate, std::vector<Group>&, Atom& atom, Box& box, Force&)
{
  auto* ensemble = dynamic_cast<Ensemble_LSC_IVR*>(&integrate.get_ensemble());
  if (
    !ensemble || ensemble->is_batch() || !(ensemble->get_sample_temperature() > 0.0) ||
    !(box.pbc_x && box.pbc_y && box.pbc_z)) {
    PRINT_INPUT_ERROR("dump_lsc_current requires periodic 3D ensemble lsc_ivr, T > 0, replicas 1.");
  }
  time_step_ = time_step;
  atomic_current_.resize(3 * atom.number_of_atoms);
  total_current_.resize(3);
  output_ = my_fopen("lsc_current.csv", "wx");
  fprintf(
    output_,
    "# seed=%llu temperature_K=%.17g volume_A3=%.17g log_weight=%.17g\n",
    static_cast<unsigned long long>(ensemble->replica_seeds().front()),
    ensemble->get_sample_temperature(),
    box.get_volume(),
    ensemble->replica_log_wigner_weights().front());
  fprintf(output_, "time_ps,Jx_eVA_ps,Jy_eVA_ps,Jz_eVA_ps\n");
}

void Dump_LSC_Current::write_current(Atom& atom, double time)
{
  compute_heat(
    atom.mass,
    atom.potential_per_atom,
    atom.virial_per_atom,
    atom.velocity_per_atom,
    atomic_current_);
  sum_current<<<3, 256>>>(atom.number_of_atoms, atomic_current_.data(), total_current_.data());
  GPU_CHECK_KERNEL
  double current[3];
  total_current_.copy_to_host(current);
  const double unit_ps = TIME_UNIT_CONVERSION * 1.e-3;
  fprintf(
    output_,
    "%.17g,%.17g,%.17g,%.17g\n",
    time * unit_ps,
    current[0] / unit_ps,
    current[1] / unit_ps,
    current[2] / unit_ps);
}

void Dump_LSC_Current::process_initial(
  int, int, int, Integrate&, Box&, std::vector<Group>&, GPU_Vector<double>&, Atom& atom, Force&)
{
  write_current(atom, 0.0);
}

void Dump_LSC_Current::end_of_step(
  int,
  int step,
  int,
  int,
  double global_time,
  double,
  Integrate&,
  Box&,
  std::vector<Group>&,
  GPU_Vector<double>&,
  Atom& atom,
  Force&)
{
  if (step == 0 && std::abs(global_time - time_step_) > 1.e-9 * time_step_) {
    PRINT_INPUT_ERROR(
      "Use dump_lsc_current on the first run with a fixed time step and fresh Wigner seed.");
  }
  if ((step + 1) % interval_ == 0) {
    write_current(atom, global_time);
  }
}

void Dump_LSC_Current::post_run(Atom&, Box&, Integrate&, int, double, double)
{
  fclose(output_);
  output_ = nullptr;
}
