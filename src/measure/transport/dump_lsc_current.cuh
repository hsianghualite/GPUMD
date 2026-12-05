/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    Codex: Fixed-origin LSC-IVR total energy current output.
*/
#pragma once
#include "measure/action.cuh"

class Dump_LSC_Current : public Action
{
public:
  explicit Dump_LSC_Current(const std::vector<std::string>& tokens);
  void pre_run(int, double, Integrate&, std::vector<Group>&, Atom&, Box&, Force&) override;
  void process_initial(
    int, int, int, Integrate&, Box&, std::vector<Group>&, GPU_Vector<double>&, Atom&, Force&)
    override;
  void end_of_step(
    int,
    int,
    int,
    int,
    double,
    double,
    Integrate&,
    Box&,
    std::vector<Group>&,
    GPU_Vector<double>&,
    Atom&,
    Force&) override;
  void post_run(Atom&, Box&, Integrate&, int, double, double) override;

private:
  void write_current(Atom& atom, double time);
  int interval_ = 1;
  double time_step_ = 0.0;
  FILE* output_ = nullptr;
  GPU_Vector<double> atomic_current_, total_current_;
};
