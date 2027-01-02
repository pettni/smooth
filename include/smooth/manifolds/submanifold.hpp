// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <cassert>
#include <utility>

#include "smooth/concepts/lie_group.hpp"

SMOOTH_BEGIN_NAMESPACE

/**
 * @brief A Submanifold is a subspace of a manifold defined by an origin m0 and a tangent subspace.
 */
template<Manifold M>
class SubManifold
{
public:
  using Coordinates = Eigen::Vector<Scalar<M>, Eigen::Dynamic>;

  /**
   * @brief Construct with full tangent space.
   */
  SubManifold() : SubManifold(::smooth::Default<M>(Dof<M> == Eigen::Dynamic ? 0 : Dof<M>)) {}

  /**
   * @brief Create a sub-manifold of M defined as
   * \[
   *      x \in M : x = x0 \oplus \sum_k \alpha_k e_{i_k},  \alpha_k \in R
   * \]
   * where the indices i_k run over the free tangent dimensions.
   *
   * @param m0 reference point
   * @param fixed_dims tangent indices held fixed, in any order. Repeated indices count once.
   *
   * Coordinates start at zero. Right-plus and right-minus act on the free
   * coordinates at m0. Use M directly for ordinary unconstrained updates.
   *
   * @note Binary operations require that both instances
   *       have identical reference points and fixed dimensions.
   */
  explicit SubManifold(M m0, Eigen::VectorXi fixed_dims = {}) : m_m0(std::move(m0)), m_fixed_dims(std::move(fixed_dims))
  {
    [[maybe_unused]] const auto in_range_pred = [&](auto x) { return x >= 0 && x < ::smooth::dof(m_m0); };
    assert(std::ranges::all_of(m_fixed_dims, in_range_pred));
    if (m_fixed_dims.size() > 1) {
      std::sort(m_fixed_dims.begin(), m_fixed_dims.end());
      const auto end = std::unique(m_fixed_dims.begin(), m_fixed_dims.end());
      if (end != m_fixed_dims.end()) { m_fixed_dims.conservativeResize(end - m_fixed_dims.begin()); }
    }
    m_u.setZero(::smooth::dof(m_m0) - m_fixed_dims.size());
  }

  /// @brief Access value in embedded space
  M m() const
  {
    if (dof() == 0) { return m_m0; }
    if (m_fixed_dims.size() == 0) { return ::smooth::rplus(m_m0, m_u); }
    return ::smooth::rplus(m_m0, expanded_coordinates());
  }

  /// @brief Right Jacobian of m() with respect to u, the free columns of dr_exp(Pu).
  Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> dr_m() const
    requires LieGroup<M>
  {
    Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> J(::smooth::dof(m_m0), dof());
    if (dof() == 0) { return J; }
    if constexpr (IsCommutative<M>) {
      J.setZero();
      for_each_free([&](Eigen::Index i, Eigen::Index j) { J(i, j) = Scalar<M>(1); });
    } else if (m_fixed_dims.size() == 0) {
      J = ::smooth::dr_exp<M>(m_u);
    } else {
      const auto full = ::smooth::dr_exp<M>(expanded_coordinates());
      for_each_free([&](Eigen::Index i, Eigen::Index j) { J.col(j) = full.col(i); });
    }
    return J;
  }

  /// @brief Access origin in embedded space
  const M & m0() const { return m_m0; }

  /// @brief Access free coordinates in the tangent space at m0
  const Coordinates & coordinates() const { return m_u; }

  /// @brief Access sorted, unique fixed dimensions
  const Eigen::VectorXi & fixed_dims() const { return m_fixed_dims; }

  /// @brief Degrees of freedom
  Eigen::Index dof() const { return m_u.size(); }

  /// @brief Right-plus
  template<typename Derived>
  SubManifold<M> rplus(const Eigen::MatrixBase<Derived> & a) const
  {
    assert(dof() == a.size());
    // An update keeps the origin and the already sorted constraints.
    SubManifold result(*this);
    result.m_u += a;
    return result;
  }

  /// @brief Right-minus
  Coordinates rminus(const SubManifold<M> & other) const
  {
    assert(m_fixed_dims == other.fixed_dims());
    assert(::smooth::rminus(m_m0, other.m0()).isZero());
    return m_u - other.m_u;
  }

private:
  M m_m0{};
  Coordinates m_u{};
  Eigen::VectorXi m_fixed_dims{};

  Tangent<M> expanded_coordinates() const
  {
    Tangent<M> full = Tangent<M>::Zero(::smooth::dof(m_m0));
    for_each_free([&](Eigen::Index i, Eigen::Index j) { full(i) = m_u(j); });
    return full;
  }

  // Map each free coordinate in the full tangent to its reduced index.
  void for_each_free(auto visit) const
  {
    Eigen::Index fixed = 0;
    const auto n       = ::smooth::dof(m_m0);
    for (Eigen::Index i = 0; i < n; ++i) {
      if (fixed < m_fixed_dims.size() && m_fixed_dims(fixed) == i) {
        ++fixed;
      } else {
        visit(i, i - fixed);
      }
    }
  }
};

namespace traits {

/// @brief Manifold specialization for SubManifold
template<Manifold M>
struct man<SubManifold<M>>
{
  using Scalar      = man<M>::Scalar;
  using PlainObject = SubManifold<M>;
  template<typename NewScalar>
  using CastT = SubManifold<typename man<M>::template CastT<NewScalar>>;

  static constexpr int Dof = -1;

  static inline Eigen::Index dof(const PlainObject & m) { return m.dof(); }

  static inline PlainObject Default(Eigen::Index dof)
  {
    return PlainObject(man<M>::Default(dof));
  }

  template<typename NewScalar>
  static inline CastT<NewScalar> cast(const PlainObject & m)
  {
    const CastT<NewScalar> origin(::smooth::cast<NewScalar>(m.m0()), m.fixed_dims());
    return origin.rplus(m.coordinates().template cast<NewScalar>());
  }

  template<typename Derived>
  static inline PlainObject rplus(const PlainObject & m, const Eigen::MatrixBase<Derived> & a)
  {
    return m.rplus(a);
  }

  static inline Eigen::Vector<Scalar, Dof> rminus(const PlainObject & m1, const PlainObject & m2)
  {
    return m1.rminus(m2);
  }
};

}  // namespace traits

SMOOTH_END_NAMESPACE
