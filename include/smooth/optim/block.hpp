// Copyright (C) 2027 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <cassert>
#include <iterator>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace detail {
struct BlockModel;
template<class F>
struct BlockObjective
{
  F & function;
};
}  // namespace detail

/// Opt into dense normal equations assembled by f.linearize(out, args...).
/// The objective is borrowed. Its operator()(args...) supplies trial residuals.
template<class F>
auto block_objective(F & f)
{ return detail::BlockObjective<F>{f}; }

/**
 * @brief Accumulate complete residual row groups into dense normal equations.
 *
 * Columns are zero-based offsets in the tangent vector of wrt(...). They may
 * be unsorted or repeated. Include all contributions to a row in one call so
 * cross terms are retained. Emit rows in the order returned by operator().
 * Inputs are consumed immediately. Storage is O(columns² + rows).
 */
class BlockAccumulator
{
public:
  explicit BlockAccumulator(Eigen::Index n) { reset(n); }

  void reset(Eigen::Index n)
  {
    H.setZero(n, n);
    g.setZero(n);
    first.setConstant(n, -1);
    residuals.clear();
  }

  /// Add a residual column and its local right Jacobian, both double precision.
  template<class R, class J>
  void add(const Eigen::MatrixBase<R> & r, const Eigen::MatrixBase<J> & jac, std::span<const Eigen::Index> columns)
  {
    assert(r.cols() == 1 && r.rows() == jac.rows() && jac.cols() == std::ssize(columns));
    const auto & Jlocal = evaluated(jac);
    Eigen::MatrixXd merged;
    for (Eigen::Index j = 0; j < jac.cols(); ++j) {
      const auto col = columns[static_cast<std::size_t>(j)];
      assert(col >= 0 && col < g.size());
      if (first[col] == -1) {
        first[col] = j;
      } else {
        // Sum opposing contributions before squaring. Only duplicates need a copy.
        if (merged.cols() == 0) { merged = Jlocal; }
        merged.col(first[col]) += merged.col(j);
        merged.col(j).setZero();
      }
    }
    for (auto col : columns) { first[col] = -1; }

    const auto residual = append(r);
    if (merged.cols() == 0) {
      scatter(residual, Jlocal, columns);
    } else {
      scatter(residual, merged, columns);
    }
  }

  /// Add a group whose columns span the full tangent in order.
  template<class R, class J>
  void add(const Eigen::MatrixBase<R> & r, const Eigen::MatrixBase<J> & jac)
  {
    assert(r.cols() == 1 && r.rows() == jac.rows() && jac.cols() == g.size());
    const auto & Jlocal = evaluated(jac);
    const auto residual = append(r);
    g.noalias() += Jlocal.transpose() * residual;
    if constexpr (J::ColsAtCompileTime == 1) {
      // Eigen treats the transpose of a column vector as a rank-one update
      // of an m-by-m matrix. Here the normal matrix is 1-by-1.
      H(0, 0) += Jlocal.squaredNorm();
    } else {
      H.selfadjointView<Eigen::Lower>().rankUpdate(Jlocal.transpose());
    }
  }

  /// Add one sparse row. Empty spans contribute only to the residual norm.
  void add_row(double residual, std::span<const double> values, std::span<const Eigen::Index> columns)
  {
    add(
      Eigen::Vector<double, 1>(residual),
      Eigen::Map<const Eigen::RowVectorXd>(values.data(), std::ssize(values)),
      columns);
  }

  /// Views of undamped J'J and J'r, valid until the next mutation.
  auto hessian() const & { return H.selfadjointView<Eigen::Lower>(); }
  auto hessian() const && = delete;
  const Eigen::VectorXd & gradient() const & { return g; }
  const Eigen::VectorXd & gradient() const && = delete;
  Eigen::Index rows() const { return std::ssize(residuals); }

  /// Use the same reduction as trial evaluation, independent of group boundaries.
  double norm() const { return Eigen::Map<const Eigen::VectorXd>(residuals.data(), rows()).stableNorm(); }

private:
  friend struct detail::BlockModel;
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  Eigen::VectorX<Eigen::Index> first;
  std::vector<double, Eigen::aligned_allocator<double>> residuals;

  // Borrow matrices and direct views. Evaluate lazy expressions just once.
  template<class J>
  static decltype(auto) evaluated(const Eigen::MatrixBase<J> & jac)
  {
    if constexpr ((J::Flags & Eigen::DirectAccessBit) != 0) {
      return jac.derived();
    } else {
      return jac.eval();
    }
  }

  template<class R>
  auto append(const Eigen::MatrixBase<R> & r)
  {
    const auto start = rows();
    residuals.resize(residuals.size() + static_cast<std::size_t>(r.rows()));
    Eigen::Map<Eigen::VectorXd> segment(residuals.data() + start, r.rows());
    segment.noalias() = r;
    return segment;
  }

  void scatter(const auto & r, const auto & jac, std::span<const Eigen::Index> columns)
  {
    for (std::size_t j = 0; j < columns.size(); ++j) {
      const auto a = jac.col(static_cast<Eigen::Index>(j));
      g[columns[j]] += a.dot(r);
      for (std::size_t i = j; i < columns.size(); ++i) {
        const auto [col, row] = std::minmax(columns[j], columns[i]);
        H(row, col) += a.dot(jac.col(static_cast<Eigen::Index>(i)));
      }
    }
  }
};

SMOOTH_END_NAMESPACE
