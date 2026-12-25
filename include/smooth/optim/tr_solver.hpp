// Copyright (C) 2023 Petter Nilsson. MIT License.

#pragma once

/**
 * @file
 * @brief Trust region algorithms for determining step size.
 */

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace detail {

// Keep symbolic state local to a single minimization. Equal dimensions and
// nonzero counts alone do not guarantee the same elimination pattern.
template<typename Scalar>
class SparseFactorization
{
  using Matrix = Eigen::SparseMatrix<Scalar>;
  Eigen::SimplicialLDLT<Matrix> ldlt;
  std::vector<int> outer, inner;

public:
  const auto & compute(Matrix & H)
  {
    H.makeCompressed();
    const auto * cols = H.outerIndexPtr();
    const auto * rows = H.innerIndexPtr();
    if (!std::equal(outer.begin(), outer.end(), cols, cols + H.outerSize() + 1) ||
        !std::equal(inner.begin(), inner.end(), rows, rows + H.nonZeros())) {
      ldlt.analyzePattern(H);
      outer.assign(cols, cols + H.outerSize() + 1);
      inner.assign(rows, rows + H.nonZeros());
    }
    ldlt.factorize(H);
    return ldlt;
  }
};

template<class J>
using Factorization = std::conditional_t<
  std::is_base_of_v<Eigen::SparseMatrixBase<J>, J>,
  SparseFactorization<typename J::Scalar>,
  Eigen::LDLT<Eigen::Matrix<typename J::Scalar, J::ColsAtCompileTime, J::ColsAtCompileTime>>>;

template<typename D2>
const auto & factor_normal_matrix(
  auto & factor,
  const auto & J,
  const Eigen::MatrixBase<D2> & d,
  const double lambda)
{
  using JType             = std::decay_t<decltype(J)>;
  static constexpr auto N = JType::ColsAtCompileTime;  // num variables

  static constexpr bool is_sparse = std::is_base_of_v<Eigen::SparseMatrixBase<JType>, JType>;

  using Ht = std::
    conditional_t<is_sparse, Eigen::SparseMatrix<typename JType::Scalar>, Eigen::Matrix<typename JType::Scalar, N, N>>;

  Ht H;
  if constexpr (!is_sparse && N == Eigen::Dynamic && std::is_floating_point_v<typename JType::Scalar>) {
    // LDLT reads only the lower triangle. Keep Eigen's unrolled product for fixed sizes.
    H.setZero(J.cols(), J.cols());
    H.template selfadjointView<Eigen::Lower>().rankUpdate(J.transpose());
  } else {
    H = J.transpose() * J;
  }
  for (auto i = 0u; i < H.rows(); ++i) { H.coeffRef(i, i) += lambda * d(i) * d(i); }

  return factor.compute(H);
}

}  // namespace detail

/**
 * @brief Solve least-squares problem using LDL' decomposition.
 *
 * The problem is
 * @code
 *     [    J      ] dx  = [ -r ]                            (1)
 *     [ sqrt(λ) D ]       [  0 ]
 * @endcode
 *
 * @param[in] J matrix of size M x N
 * @param[in] d positive vector of size N representing diagonal of D
 * @param[in] r vector of size M
 * @param[in] lambda non-zero number
 * @param[out] dphi optionally calculate derivative ϕ'(λ)
 *
 * ϕ is the norm of the scaled solution as a function of λ:
 * @code
 *  ϕ(λ) = || D dx || = || D (J' J + λ D'D)^{-1} J' r ||
 * @endcode
 *
 * The system (1) is solved via LDLt factorization of the left-hand side of the
 * normal equations
 * @code
 *   (J' J + λ D' D) dx = -J' r.
 * @endcode
 */
template<typename D2, typename D3>
auto solve_linear_ldlt(
  const auto & J,
  const Eigen::MatrixBase<D2> & d,
  const Eigen::MatrixBase<D3> & r,
  const double lambda,
  std::optional<std::reference_wrapper<double>> dphi = {})
  -> Eigen::Vector<typename std::decay_t<decltype(J)>::Scalar, std::decay_t<decltype(J)>::ColsAtCompileTime>
{
  using JType             = std::decay_t<decltype(J)>;
  using Scalar            = typename JType::Scalar;
  static constexpr auto N = JType::ColsAtCompileTime;  // num variables

  detail::Factorization<JType> factor;
  const auto & ldlt = detail::factor_normal_matrix(factor, J, d, lambda);
  const Eigen::Vector<Scalar, N> x = ldlt.solve(-J.transpose() * r);

  if (dphi.has_value()) {
    const Eigen::Vector<Scalar, N> Dx  = -d.cwiseProduct(x);
    const Eigen::Vector<Scalar, N> d_q = d.cwiseProduct(Dx);
    const Eigen::Vector<Scalar, N> y   = ldlt.solve(d_q);
    dphi->get()                        = -d.cwiseProduct(Dx.normalized()).dot(y);
  }

  return x;
}

namespace detail {

template<class J>
auto trust_region_step(Factorization<J> & factor, const J & jac, const auto & d, const auto & r, double delta)
{
  using Scalar = typename J::Scalar;
  const double lambda = 1. / delta;
  Eigen::Vector<Scalar, J::ColsAtCompileTime> dx;
  if constexpr (J::ColsAtCompileTime == 1 && std::is_floating_point_v<Scalar>) {
    // A single parameter needs no pivoting. Match Eigen LDLT's zero-pivot threshold.
    const Scalar pivot = jac.squaredNorm() + lambda * d(0) * d(0);
    dx(0) = pivot > std::numeric_limits<Scalar>::min() ? -jac.col(0).dot(r) / pivot : Scalar(0);
  } else {
    const auto & ldlt = factor_normal_matrix(factor, jac, d, lambda);
    dx = ldlt.solve(-jac.transpose() * r);
  }
  return std::make_pair(std::move(dx), lambda);
}

}  // namespace detail

/**
 * @brief Approximately solve trust-region step determination problem.
 *
 * The step determination problem is to find the minimizing dx of
 *
 * @code
 *  min 0.5 || J dx  + r ||^2  s.t. || D dx || ≤ Δ          (1)
 * @endcode
 *
 * @param J matrix of size M x N
 * @param d vector of size N representing diagonal of D
 * @param r vector of size M
 * @param Delta trust region size
 *
 * @return {dx, λ} where dx is the (approximate) minimizer of (1) and λ is the corresponding
 * Lagrange multiplier for the inequality constraints.
 *
 * @note The current implementation sets the Lagrange multiplier to λ = 1 / Δ.
 *
 * # Theory
 *
 * It can be shown that (1) is equivalent to
 * @code
 *  min 0.5 ( || J dx + r ||^2 + λ || D dx ||^2 )           (2)
 * @endcode
 *
 * for some λ that satisfies the complimentarity condition
 *    λ (|| D dx || - Δ) = 0.
 *
 * in turn, (2) is equivalent to
 * @code
 *  min || [    J      ] dx  + [ r ] ||^2                   (3)
 *      || [ sqrt(λ) D ]       [ 0 ] ||
 * @endcode
 *
 * which is the least-squares solution to
 *
 * @code
 *  [    J      ] dx  = [ -r ]                              (4)
 *  [ sqrt(λ) D ]       [  0 ]
 * @endcode
 *
 * with normal equations
 *
 * @code
 *  (J' J + λ D' D) dx = - J' r                             (5)
 * @endcode
 */
template<typename D2, typename D3>
auto solve_trust_region(
  const auto & J, const Eigen::MatrixBase<D2> & d, const Eigen::MatrixBase<D3> & r, const double Delta) -> std::
  pair<Eigen::Vector<typename std::decay_t<decltype(J)>::Scalar, std::decay_t<decltype(J)>::ColsAtCompileTime>, double>
{
  detail::Factorization<std::decay_t<decltype(J)>> factor;
  return detail::trust_region_step(factor, J, d, r, Delta);
}

SMOOTH_END_NAMESPACE
