// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

/**
 * @file
 * @brief Evaluation of cumulative Lie group splines.
 */

#include <array>
#include <cassert>
#include <optional>

#include "../detail/traits.hpp"
#include "../lie_groups.hpp"
#include "../polynomial/basis.hpp"
#include "common.hpp"

SMOOTH_BEGIN_NAMESPACE

/**
 * @brief Optional outputs for cumulative spline evaluation with N inputs.
 *
 * Each field refers to caller-owned storage. Request any subset. Time
 * derivatives are with respect to u. Jacobian columns follow the input order.
 */
template<LieGroup G, int N>
struct CSplineOutputs
{
  OptTangent<G> vel{};                 ///< Velocity
  OptTangent<G> acc{};                 ///< Acceleration
  OptTangent<G> jer{};                 ///< Jerk
  OptSplineJacobian<G, N - 1> dg{};    ///< Right Jacobian of the pose
  OptSplineJacobian<G, N - 1> dvel{};  ///< Velocity Jacobian
  OptSplineJacobian<G, N - 1> dacc{};  ///< Acceleration Jacobian
};

/**
 * @brief Evaluate the product of exponentials for K tangent increments.
 *
 * @param[in] vs range of K tangent increments
 * @param[in] Bcum cumulative basis matrix of size (K+1) x (K+1)
 * @param[in] u spline parameter
 * @param[out] out time derivatives and Jacobians with respect to the increments
 */
template<int K, LieGroup G>
  requires(K > 0)
G cspline_eval_vs(
  std::ranges::sized_range auto && vs,
  const MatrixType auto & Bcum,
  Scalar<G> u,
  CSplineOutputs<G, K> out = {}) noexcept;

/**
 * @brief Evaluate a cumulative spline from K+1 knots.
 *
 * @code
 * auto pose = cspline_eval_gs<3>(knots, Bcum, u, {.vel = v, .dg = J});
 * @endcode
 *
 * @param[in] gs range of K+1 knots
 * @param[in] Bcum cumulative basis matrix of size (K+1) x (K+1)
 * @param[in] u spline parameter
 * @param[out] out time derivatives and Jacobians with respect to the knots
 */
template<int K, std::ranges::sized_range R, LieGroup G = std::ranges::range_value_t<R>>
  requires(K > 0)
G cspline_eval_gs(R && gs, const MatrixType auto & Bcum, Scalar<G> u, CSplineOutputs<G, K + 1> out = {}) noexcept;

SMOOTH_END_NAMESPACE
#include "detail/cumulative_spline_impl.hpp"
