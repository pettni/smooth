// Copyright (C) 2023 Petter Nilsson. MIT License.

#pragma once

/**
 * @file
 * @brief Trust region algorithms for determining step size.
 */

#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace detail {

// For tall systems the lower triangle of J'J can be much smaller than J.
// Accumulate row outer products in input order, keeping structural zeros so
// numerical cancellation does not change the symbolic factorization.
template<typename Scalar>
class SparseGram
{
  Eigen::VectorXi offsets, columns;
  Eigen::VectorX<Scalar> values;
  Eigen::MatrixX<Scalar> sums;
  Eigen::ArrayXX<bool> present;

public:
  void compute(Eigen::SparseMatrix<Scalar> & H, const Eigen::SparseMatrix<Scalar> & J)
  {
    const auto n   = J.cols();
    const auto nnz = J.nonZeros();
    // Bound the quadratic workspace and scan by the input's stored entries.
    if (n == 0 || n > nnz / n) {
      H = J.transpose() * J;
      return;
    }

    // Gather rows in reusable buffers. Fill backwards so each row ends up
    // sorted by column and the running end offsets become start offsets.
    offsets.setZero(J.rows() + 1);
    if (nnz > values.size()) {
      // Small changes in sparsity should not reallocate both buffers every iteration.
      const auto capacity = std::max(nnz, values.size() + values.size() / 4);
      columns.resize(capacity);
      values.resize(capacity);
    }
    using Entry = typename Eigen::SparseMatrix<Scalar>::InnerIterator;
    for (Eigen::Index j = 0; j < n; ++j) {
      for (Entry x(J, j); x; ++x) { ++offsets[x.row()]; }
    }
    for (Eigen::Index i = 1; i <= J.rows(); ++i) { offsets[i] += offsets[i - 1]; }
    for (Eigen::Index j = n; j-- > 0;) {
      for (Entry x(J, j); x; ++x) {
        const int pos = --offsets[x.row()];
        columns[pos]  = static_cast<int>(j);
        values[pos]   = x.value();
      }
    }

    sums.setZero(n, n);
    present.setConstant(n, n, false);
    for (Eigen::Index i = 0; i < J.rows(); ++i) {
      const int end = offsets[i + 1];
      for (int a = offsets[i]; a < end; ++a) {
        auto col  = sums.col(columns[a]);
        auto mask = present.col(columns[a]);
        for (int b = a; b < end; ++b) {
          col[columns[b]] += values[a] * values[b];
          mask[columns[b]] = true;
        }
      }
    }

    H.resize(n, n);
    H.reserve(n * (n + 1) / 2);
    for (Eigen::Index j = 0; j < n; ++j) {
      H.startVec(j);
      H.insertBack(j, j) = sums(j, j);  // damping needs even empty diagonals
      for (Eigen::Index i = j + 1; i < n; ++i) {
        if (present(i, j)) { H.insertBack(i, j) = sums(i, j); }
      }
    }
    H.finalize();
  }
};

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

template<class J>
using NormalMatrix = std::conditional_t<
  std::is_base_of_v<Eigen::SparseMatrixBase<J>, J>,
  Eigen::SparseMatrix<typename J::Scalar>,
  Eigen::Matrix<typename J::Scalar, J::ColsAtCompileTime, J::ColsAtCompileTime>>;

template<class J>
void form_normal_matrix(NormalMatrix<J> & H, const J & jac)
{
  if constexpr (!std::is_base_of_v<Eigen::SparseMatrixBase<J>, J> && J::ColsAtCompileTime == Eigen::Dynamic &&
                std::is_floating_point_v<typename J::Scalar>) {
    // LDLT reads only the lower triangle. Keep Eigen's unrolled product for fixed sizes.
    H.setZero(jac.cols(), jac.cols());
    H.template selfadjointView<Eigen::Lower>().rankUpdate(jac.transpose());
  } else {
    H = jac.transpose() * jac;
  }
}

// A retry changes only the damping. Keep the undamped diagonal so large changes
// in lambda never lose the original coefficients to cancellation.
template<class J>
class NormalEquations
{
  using Scalar = typename J::Scalar;
  using Vector = Eigen::Vector<Scalar, J::ColsAtCompileTime>;

  struct NoWorkspace
  {};
  static constexpr bool use_sparse_gram =
    std::is_same_v<J, Eigen::SparseMatrix<Scalar>> && std::is_floating_point_v<Scalar>;
  [[no_unique_address]] std::conditional_t<use_sparse_gram, SparseGram<Scalar>, NoWorkspace> gram;
  Factorization<J> factor;
  NormalMatrix<J> H;
  Vector diagonal, rhs;

public:
  const Vector & update(const J & jac, const auto & r)
  {
    if constexpr (use_sparse_gram) {
      gram.compute(H, jac);
    } else {
      form_normal_matrix(H, jac);
    }
    diagonal      = std::as_const(H).diagonal();
    rhs.noalias() = -jac.transpose() * r;
    return diagonal;
  }

  Vector solve(const auto & d, double lambda)
  {
    for (Eigen::Index i = 0; i < H.rows(); ++i) { H.coeffRef(i, i) = diagonal(i) + lambda * d(i) * d(i); }
    if constexpr (J::ColsAtCompileTime == 1 && std::is_floating_point_v<Scalar>) {
      // Match Eigen LDLT's zero-pivot threshold without pivoting a scalar.
      return Vector(H(0, 0) > std::numeric_limits<Scalar>::min() ? rhs(0) / H(0, 0) : Scalar(0));
    } else {
      return factor.compute(H).solve(rhs);
    }
  }
};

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
  detail::NormalMatrix<JType> H;
  detail::form_normal_matrix(H, J);
  for (Eigen::Index i = 0; i < H.rows(); ++i) { H.coeffRef(i, i) += lambda * d(i) * d(i); }
  const auto & ldlt = factor.compute(H);
  const Eigen::Vector<Scalar, N> x = ldlt.solve(-J.transpose() * r);

  if (dphi.has_value()) {
    const Eigen::Vector<Scalar, N> Dx  = -d.cwiseProduct(x);
    const Eigen::Vector<Scalar, N> d_q = d.cwiseProduct(Dx);
    const Eigen::Vector<Scalar, N> y   = ldlt.solve(d_q);
    dphi->get()                        = -d.cwiseProduct(Dx.normalized()).dot(y);
  }

  return x;
}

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
  using Jacobian = std::decay_t<decltype(J)>;
  const double lambda = 1. / Delta;
  if constexpr (Jacobian::ColsAtCompileTime == 1 && std::is_floating_point_v<typename Jacobian::Scalar>) {
    detail::NormalEquations<Jacobian> equations;
    equations.update(J, r);
    return {equations.solve(d, lambda), lambda};
  } else {
    return {solve_linear_ldlt(J, d, r, lambda), lambda};
  }
}

SMOOTH_END_NAMESPACE
