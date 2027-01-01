// Copyright (C) 2027 Petter Nilsson. MIT License.

#pragma once

#include <limits>
#include <tuple>
#include <utility>

#include "smooth/detail/math.hpp"
#include "smooth/diff.hpp"
#include "smooth/optim/block.hpp"
#include "smooth/optim/tr_solver.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace detail {

// A workspace lasts for one solve. A model is valid only at its linearization
// point, including any retries with different damping.
template<diff::Type D, class F, class X>
struct JacobianModel
{
  using Values              = decltype(diff::dr<1, D>(std::declval<F &>(), std::declval<X &>()));
  using Jacobian            = std::decay_t<std::tuple_element_t<1, Values>>;
  using Workspace           = NormalEquations<Jacobian>;
  static constexpr int Cols = Jacobian::ColsAtCompileTime;

  Workspace & equations;
  Values values;
  double norm;

  // Construct in place to preserve borrowed results and avoid copying sparse matrices.
  JacobianModel(Workspace & work, F & f, X & x)
      : equations(work), values(diff::dr<1, D>(f, x)), norm(std::get<0>(values).stableNorm())
  {}

  static double trial_norm(auto & f, const auto & xp) { return std::apply(f, xp).stableNorm(); }
  Eigen::Index rows() const { return std::get<1>(values).rows(); }
  Eigen::Index cols() const { return std::get<1>(values).cols(); }
  const auto & diagonal() { return equations.update(std::get<1>(values), std::get<0>(values)); }
  auto solve(const auto & d, double lambda) { return equations.solve(d, lambda); }
  double prediction(const auto & dx) const
  {
    const auto & [r, J] = values;
    return 1. - fpow<2>((r + J * dx).stableNorm() / norm);
  }
};

struct BlockModel
{
  static constexpr int Cols = Eigen::Dynamic;
  struct Workspace
  {
    BlockAccumulator blocks{0};
    Eigen::LDLT<Eigen::MatrixXd> factor;
    Eigen::VectorXd undamped;
  };

  Workspace & work;
  double norm;

  BlockModel(Workspace & workspace, auto & f, auto & x) : work(workspace)
  {
    std::apply(
      [&](const auto &... args) {
        work.blocks.reset((dof(args) + ...));
        f.linearize(work.blocks, args...);
      },
      x);
    norm = work.blocks.norm();
  }

  static double trial_norm(auto & f, const auto & xp)
  {
    // Eigen's reduction order depends on alignment. Normalize borrowed views to
    // the same alignment as the accumulated residuals. Owned vectors move directly.
    const Eigen::VectorXd trial = std::apply(f, xp);
    return trial.stableNorm();
  }
  Eigen::Index rows() const { return work.blocks.rows(); }
  Eigen::Index cols() const { return work.blocks.gradient().size(); }
  auto diagonal() const { return work.blocks.H.diagonal(); }
  Eigen::VectorXd solve(const Eigen::VectorXd & d, double lambda)
  {
    auto & [blocks, factor, undamped] = work;
    undamped                          = diagonal();
    blocks.H.diagonal().array() += lambda * d.array().square();
    factor.compute(blocks.H);
    blocks.H.diagonal() = undamped;
    return -factor.solve(blocks.gradient());
  }
  double prediction(const Eigen::VectorXd & dx) const
  {
    // Evaluate the undamped quadratic without materializing a global Jacobian.
    const auto step        = dx / norm;
    const double reduction = -step.dot(2. * (work.blocks.gradient() / norm) + work.blocks.hessian() * step);
    // Treat decreases below the resolution of the norm ratio as stationary.
    return reduction <= std::numeric_limits<double>::epsilon() / 2 ? 0. : reduction;
  }
};

}  // namespace detail

SMOOTH_END_NAMESPACE
