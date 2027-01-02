// Copyright (C) 2022 Petter Nilsson. MIT License.

#pragma once

#include <chrono>
#include <optional>
#include <print>
#include <type_traits>
#include <utility>

#include <Eigen/Sparse>

#include "detail/math.hpp"
#include "diff.hpp"
#include "optim/linearization.hpp"
#include "optim/residual_blocks.hpp"
#include "optim/tr_strategy.hpp"

SMOOTH_BEGIN_NAMESPACE

/// Solver settings with a value-type trust-region strategy.
template<TrustRegionStrategy Strategy>
struct MinimizeOptionsFor
{
  /// Initial state. Each solve updates its own copy, including on rejected trials.
  Strategy strat{};
  /// relative parameter tolerance for convergence
  double ptol{1e-6};
  /// relative function tolerance for convergence
  double ftol{1e-6};
  /// maximum number of iterations
  std::size_t max_iter{1000};
  /// print solver status to stdout
  bool verbose{false};
};

/// Default solver settings. Use MinimizeOptionsFor<DisneyStrategy> to select another strategy.
using MinimizeOptions = MinimizeOptionsFor<CeresStrategy>;

struct SolveResult
{
  enum class Status { Ftol, Ptol, MaxIters } status;
  unsigned iter;
  std::chrono::nanoseconds time;
};

namespace detail {

// The third argument to minimize can be either a callback or options.
template<class T>
inline constexpr bool is_minimize_options = false;

template<class S>
inline constexpr bool is_minimize_options<MinimizeOptionsFor<S>> = true;

template<class Model, TrustRegionStrategy Strategy>
SolveResult minimize_impl(auto & f, auto & x, auto & cb, const MinimizeOptionsFor<Strategy> & opts)
{
  std::optional<SolveResult::Status> status = {};
  const auto t0                             = std::chrono::high_resolution_clock::now();
  auto iter                                 = 0u;
  auto strat                                = opts.strat;
  typename Model::Workspace workspace;
  std::optional<Model> model;
  Eigen::Vector<double, Model::Cols> d;
  double current_norm = 0;

  std::apply(cb, x);

  for (; iter < opts.max_iter && !status.has_value(); ++iter) {
    // A rejected trial changes the trust region, but leaves the linearization point fixed.
    if (!model) {
      model.emplace(workspace, f, x);
      current_norm = model->norm;
      if (opts.verbose && iter == 0) {
        std::println("Optimizing {} residuals in {} degrees of freedom", model->rows(), model->cols());
      }
      if (current_norm == 0) {
        status = SolveResult::Status::Ftol;
        break;
      }

      // The diagonal of J'J already contains the squared column norms.
      const auto & diagonal = model->diagonal();
      d                     = diagonal.cwiseSqrt().unaryExpr([](double el) { return std::clamp(el, 1e-6, 1e32); });
    }

    // trust region step
    const double Delta = strat.get_delta();
    const auto dx      = model->solve(d, 1. / Delta);

    const double step_norm = d.cwiseProduct(dx).stableNorm();
    const double pred_red  = model->prediction(dx);
    if (!(pred_red > 0)) {
      // A stationary model can round to zero reduction. Never commit this trial.
      if (step_norm == 0 || step_norm < opts.ptol * static_cast<double>(dx.size())) {
        status = SolveResult::Status::Ptol;
        break;
      }
      strat.step_and_update(0.);
      continue;
    }

    const auto xp           = wrt_rplus(x, dx);
    const double trial_norm = Model::trial_norm(f, xp);
    const double actu_red   = 1. - fpow<2>(trial_norm / current_norm);
    const double rho        = actu_red / pred_red;
    const bool take_step    = strat.step_and_update(rho);

    if (opts.verbose) {
      if (iter % 25 == 0) {
        std::println("  ITER   TIME(ms)       ||r||      DELTA        RHO    ||D dx||      ||D||  STEP");
      }
      const auto elapsed = std::chrono::high_resolution_clock::now() - t0;
      std::println(
        "{:6} {:10} {:11.4e} {:10.2e} {:10.2e} {:11.3e} {:10.2e}  {}",
        iter,
        std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count(),
        current_norm,
        Delta,
        rho,
        step_norm,
        d.norm(),
        take_step ? "accept" : "reject");
    }

    // step
    if (take_step) {
      current_norm = trial_norm;
      model.reset();
      x = xp;

      // execute callback on updated value
      std::apply(cb, x);

      // check for convergence
      if (std::abs(actu_red) < opts.ftol && pred_red < opts.ftol && rho <= 2.) {
        status = SolveResult::Status::Ftol;
      } else if (step_norm < opts.ptol * static_cast<double>(dx.size())) {
        status = SolveResult::Status::Ptol;
      }
    }
  }

  const auto elapsed = std::chrono::high_resolution_clock::now() - t0;
  if (opts.verbose && opts.max_iter > 0) {
    std::println(
      "Iterations: {}  Time: {} ms  {} ||r||: {:.4e}",
      iter,
      std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count(),
      model ? "Model" : "Accepted trial",
      current_norm);
  }

  return {.status = status.value_or(SolveResult::Status::MaxIters), .iter = iter, .time = elapsed};
}

}  // namespace detail

/**
 * @brief Find a minimum of the non-linear least-squares problem
 *
 * \f[
 *  \min_{x} \sum_i \| f(x)_i \|^2
 * \f]
 *
 * @tparam D differentiation method to use in solver (see diff::Type in diff.hpp)
 * @param f function to minimize
 * @param x reference tuple of arguments to f
 * @param cb callback cb: decltype(x) -> void to be called on each iteration
 * @param opts solver options
 *
 * All arguments in x as well as the return type \f$f(x)\f$ must satisfy
 * the Manifold concept.
 */
template<diff::Type D, class F, class X, TrustRegionStrategy Strategy = CeresStrategy>
SolveResult minimize(F && f, X && x, auto && cb, const MinimizeOptionsFor<Strategy> & opts = {})
  requires(!detail::is_minimize_options<std::remove_cvref_t<decltype(cb)>>)
{
  if constexpr (detail::is_residual_blocks<std::remove_cvref_t<F>>) {
    detail::ResidualObjective<D, F> objective{f};
    return detail::minimize_impl<detail::BlockModel>(objective, x, cb, opts);
  } else {
    using Model = detail::JacobianModel<D, std::remove_reference_t<F>, std::remove_reference_t<X>>;
    return detail::minimize_impl<Model>(f, x, cb, opts);
  }
}

/// Solve using complete row groups supplied by the wrapped objective.
template<diff::Type D, class F, TrustRegionStrategy Strategy = CeresStrategy>
SolveResult minimize(detail::BlockObjective<F> f, auto && x, auto && cb, const MinimizeOptionsFor<Strategy> & opts = {})
  requires(!detail::is_minimize_options<std::remove_cvref_t<decltype(cb)>>)
{
  static_assert(D == diff::Type::Default || D == diff::Type::Analytic, "Differentiate local blocks inside linearize()");
  return detail::minimize_impl<detail::BlockModel>(f.function, x, cb, opts);
}

/**
 * @brief Find a minimum of the non-linear least-squares problem
 *
 * \f[
 *  \min_{x} \sum_i \| f(x)_i \|^2
 * \f]
 *
 * @param f residuals to minimize
 * @param x reference tuple of arguments to f
 * @param opts solver options
 *
 * All arguments in x as well as the return type \f$f(x)\f$ must satisfy
 * the Manifold concept.
 */
template<diff::Type D = diff::Type::Default, TrustRegionStrategy Strategy = CeresStrategy>
SolveResult minimize(auto && f, auto && x, const MinimizeOptionsFor<Strategy> & opts = {})
{
  static constexpr auto do_nothing = [](const auto &...) {};
  return minimize<D>(std::forward<decltype(f)>(f), std::forward<decltype(x)>(x), do_nothing, opts);
}

SMOOTH_END_NAMESPACE
