// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

/**
 * @file
 * @brief Evaluation of cumulative Lie group splines.
 */

#include <array>
#include <cassert>
#include <optional>
#include <utility>

#include "../detail/traits.hpp"
#include "../lie_groups.hpp"
#include "../polynomial/basis.hpp"
#include "common.hpp"

SMOOTH_BEGIN_NAMESPACE

/**
 * @brief Evaluate a cumulative spline of order \f$K\f$ from differences.
 * \f[
 *   g = \prod_{i=1}^{K} \exp ( \tilde B_i(u) * v_i )
 * \f]
 *
 * @tparam K spline order (number of basis functions)
 * @tparam G lie group type
 * @param[in] vs range of differences v_i (must be of size K)
 * @param[in] Bcum matrix of cumulative base coefficients (size K+1 x K+1)
 * @param[in] u time point to evaluate spline at (clamped to [0, 1])
 * @param[out] vel calculate first order derivative w.r.t. u
 * @param[out] acc calculate second order derivative w.r.t. u
 * @param[out] jer calculate third order derivative w.r.t. u
 *
 * @return g
 */
template<int K, LieGroup G>
  requires(K > 0)
inline G cspline_eval_vs(
  std::ranges::sized_range auto && vs,
  const MatrixType auto & Bcum,
  Scalar<G> u,
  OptTangent<G> vel = {},
  OptTangent<G> acc = {},
  OptTangent<G> jer = {}) noexcept;

/**
 * @brief Derivatives of a cumulative spline w.r.t. the differences.
 * \f[
 *   \mathrm{d}^r \left( \prod_{i=1}^{K} \exp ( \tilde B_i(u) * v_i ) \right)_{v_1, \ldots, v_k}
 * \f]
 * where \f$ \tilde B_i \f$ are cumulative basis functins and \f$ v_i = g_i - g_{i-1} \f$.
 *
 * @tparam K spline order (number of basis functions)
 * @tparam G lie group type
 * @param[in] vs range of differences v_i (must be of size K)
 * @param[in] Bcum matrix of cumulative base coefficients (size K+1 x K+1)
 * @param[in] u time point to evaluate spline at (clamped to [0, 1])
 * @param[out] dvel_dvs derivatives of velocity w.r.t. vs
 * @param[out] dacc_dvs derivatives of acceleration w.r.t. vs
 *
 * @return dg_dvs derivatives of value w.r.t. vs
 */
template<int K, LieGroup G>
  requires(K > 0)
SplineJacobian<G, K - 1> cspline_eval_dg_dvs(
  std::ranges::sized_range auto && vs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptSplineJacobian<G, K - 1> dvel_dvs = {},
  OptSplineJacobian<G, K - 1> dacc_dvs = {}) noexcept;

/**
 * @brief Evaluate a cumulative basis spline of order K from coefficients.
 * \f[
 *   g = g_0 * \prod_{i=1}^{K} \exp ( \tilde B_i(u) * v_i ),
 * \f]
 * where \f$ \tilde B \f$ are cumulative basis functions and \f$ v_i = g_i - g_{i-1} \f$.
 *
 * @tparam K spline order
 *
 * @param[in] gs LieGroup control points \f$ g_0, g_1, \ldots, g_K \f$ (must be of size K +
 * 1)
 * @param[in] Bcum matrix of cumulative base coefficients (size K+1 x K+1)
 * @param[in] u time point to evaluate spline at (clamped to [0, 1])
 * @param[out] vel calculate first order derivative w.r.t. u
 * @param[out] acc calculate second order derivative w.r.t. u
 * @param[out] jer calculate third order derivative w.r.t. u
 */
template<int K, std::ranges::sized_range R, LieGroup G = std::ranges::range_value_t<R>>
  requires(K > 0)
inline G cspline_eval_gs(
  R && gs,
  const MatrixType auto & Bcum,
  Scalar<G> u,
  OptTangent<G> vel = {},
  OptTangent<G> acc = {},
  OptTangent<G> jer = {}) noexcept;

/**
 * @brief Derivatives of a cumulative spline w.r.t. the coefficients.
 * \f[
 *   \mathrm{d}^r \left( \prod_{i=1}^{K} \exp ( \tilde B_i(u) * v_i ) \right)_{g_0, \ldots, g_k}
 * \f]
 * where \f$ \tilde B_i \f$ are cumulative basis functins and \f$ v_i = g_i - g_{i-1} \f$.
 *
 * @tparam K spline order (number of basis functions)
 *
 * @param[in] gs LieGroup control points \f$ g_0, g_1, \ldots, g_K \f$ (must be of size K +
 * 1)
 * @param[in] Bcum matrix of cumulative base coefficients (size K+1 x K+1)
 * @param[in] u time point to evaluate spline at (clamped to [0, 1])
 * @param[out] dvel_dgs derivatives of velocity w.r.t. gs
 * @param[out] dacc_dgs derivatives of acceleration w.r.t. gs
 *
 * @return dg_dgs derivatives of value w.r.t. gs
 */
template<int K, std::ranges::sized_range R, LieGroup G = std::ranges::range_value_t<R>>
  requires(K > 0)
SplineJacobian<G, K> cspline_eval_dg_dgs(
  R && gs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptSplineJacobian<G, K> dvel_dgs = {},
  OptSplineJacobian<G, K> dacc_dgs = {}) noexcept;

/**
 * @brief Evaluate a cumulative spline and its right Jacobian with respect to the knots.
 *
 * Returns the same pair as calling cspline_eval_gs and cspline_eval_dg_dgs
 * at the same parameter, sharing the relative logarithms and product of exponentials.
 * All optional outputs may be requested independently. Time derivatives are with
 * respect to u, before scaling by the duration of the interval.
 *
 * @param[in] gs range of K+1 knots
 * @param[in] Bcum cumulative basis coefficient matrix of size (K+1) x (K+1)
 * @param[in] u spline parameter
 * @param[out] vel velocity
 * @param[out] acc acceleration
 * @param[out] jer jerk
 * @param[out] dvel_dgs velocity Jacobian with respect to the knots
 * @param[out] dacc_dgs acceleration Jacobian with respect to the knots
 * @return pair of spline value and its knot Jacobian
 */
template<int K, std::ranges::sized_range R, LieGroup G = std::ranges::range_value_t<R>>
  requires(K > 0)
std::pair<G, SplineJacobian<G, K>> cspline_eval_gs_with_jacobian(
  R && gs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptTangent<G> vel                = {},
  OptTangent<G> acc                = {},
  OptTangent<G> jer                = {},
  OptSplineJacobian<G, K> dvel_dgs = {},
  OptSplineJacobian<G, K> dacc_dgs = {}) noexcept;

SMOOTH_END_NAMESPACE
#include "detail/cumulative_spline_impl.hpp"
