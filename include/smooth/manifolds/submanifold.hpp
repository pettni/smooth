// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <cassert>
#include <utility>

#include "smooth/concepts/lie_group.hpp"

SMOOTH_BEGIN_NAMESPACE

/**
 * @brief A fixed parameterization \(m(u) = m_0 \oplus P u\) in the tangent at an origin.
 *
 * P inserts zeros at the fixed indices. Right-plus and right-minus act on u
 * directly, so step order does not change the represented set. For a periodic
 * manifold, different coordinates can represent the same ambient value.
 *
 * Use M directly for ordinary local updates without fixed coordinates.
 */
template<Manifold M>
class SubManifold
{
public:
  using Coordinates = Eigen::Vector<Scalar<M>, Eigen::Dynamic>;

  SubManifold() : SubManifold(::smooth::Default<M>(Dof<M> == Eigen::Dynamic ? 0 : Dof<M>)) {}

  /// @brief Start at the origin with zero reduced coordinates.
  /// @param fixed_dims Tangent indices held at zero, in any order. Repeated indices count once.
  explicit SubManifold(M origin, Eigen::VectorXi fixed_dims = {})
      : m_origin(std::move(origin)), m_fixed_dims(std::move(fixed_dims))
  {
    const auto n = ::smooth::dof(m_origin);
    assert(std::ranges::all_of(m_fixed_dims, [n](int i) { return i >= 0 && i < n; }));
    if (m_fixed_dims.size() > 1) {
      std::sort(m_fixed_dims.begin(), m_fixed_dims.end());
      const auto end = std::unique(m_fixed_dims.begin(), m_fixed_dims.end());
      if (end != m_fixed_dims.end()) { m_fixed_dims.conservativeResize(end - m_fixed_dims.begin()); }
    }
    m_u.setZero(n - m_fixed_dims.size());
  }

  /// @brief Evaluate the ambient value at the stored coordinates.
  M m() const
  {
    if (dof() == 0) { return m_origin; }
    if (m_fixed_dims.size() == 0) { return ::smooth::rplus(m_origin, m_u); }
    return ::smooth::rplus(m_origin, expanded_coordinates());
  }

  /// @brief Right Jacobian of m() with respect to u, the free columns of dr_exp(Pu).
  Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> dr_m() const
    requires LieGroup<M>
  {
    Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> J(::smooth::dof(m_origin), dof());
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

  /// @brief Fixed origin of the parameterization.
  const M & m0() const { return m_origin; }

  /// @brief Reduced coordinates in the tangent at the origin.
  const Coordinates & coordinates() const { return m_u; }

  /// @brief Sorted, unique indices fixed at zero in the origin tangent.
  const Eigen::VectorXi & fixed_dims() const { return m_fixed_dims; }

  Eigen::Index dof() const { return m_u.size(); }

  template<typename Derived>
  SubManifold rplus(const Eigen::MatrixBase<Derived> & a) const
  {
    assert(dof() == a.size());
    SubManifold result(*this);
    result.m_u += a;
    return result;
  }

  /// @pre Both points have the same origin and fixed indices.
  Coordinates rminus(const SubManifold & other) const
  {
    assert(dof() == other.dof());
    assert(fixed_dims() == other.fixed_dims());
    assert(::smooth::rminus(m0(), other.m0()).isZero());
    return m_u - other.m_u;
  }

private:
  M m_origin;
  Eigen::VectorXi m_fixed_dims;
  Coordinates m_u;

  Tangent<M> expanded_coordinates() const
  {
    Tangent<M> full = Tangent<M>::Zero(::smooth::dof(m_origin));
    for_each_free([&](Eigen::Index i, Eigen::Index j) { full(i) = m_u(j); });
    return full;
  }

  // Map each free coordinate in the origin tangent to its reduced index.
  void for_each_free(auto visit) const
  {
    Eigen::Index fixed = 0;
    const auto n       = ::smooth::dof(m_origin);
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

template<Manifold M>
struct man<SubManifold<M>>
{
  using Scalar      = man<M>::Scalar;
  using PlainObject = SubManifold<M>;
  template<typename NewScalar>
  using CastT = SubManifold<typename man<M>::template CastT<NewScalar>>;

  static constexpr int Dof = Eigen::Dynamic;

  static inline Eigen::Index dof(const PlainObject & m) { return m.dof(); }

  static inline PlainObject Default(Eigen::Index dof) { return PlainObject(man<M>::Default(dof)); }

  template<typename NewScalar>
  static inline CastT<NewScalar> cast(const PlainObject & m)
  {
    const CastT<NewScalar> origin(::smooth::cast<NewScalar>(m.m0()), m.fixed_dims());
    return origin.rplus(m.coordinates().template cast<NewScalar>());
  }

  template<typename Derived>
  static inline PlainObject rplus(const PlainObject & m, const Eigen::MatrixBase<Derived> & a)
  { return m.rplus(a); }

  static inline Eigen::Vector<Scalar, Dof> rminus(const PlainObject & m1, const PlainObject & m2)
  { return m1.rminus(m2); }
};

}  // namespace traits

SMOOTH_END_NAMESPACE
