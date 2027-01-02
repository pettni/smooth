// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <cassert>
#include <utility>

#include "masked.hpp"
#include "smooth/concepts/lie_group.hpp"

SMOOTH_BEGIN_NAMESPACE

/**
 * @brief A fixed parameterization \(m(u) = m_0 \oplus P u\) in the tangent at an origin.
 *
 * P inserts zeros at the fixed indices. Right-plus and right-minus act on u
 * directly, so step order does not change the represented set. For a periodic
 * manifold, different coordinates can represent the same ambient value.
 *
 * Use MaskedManifold instead to restrict each step in the current tangent.
 */
template<Manifold M>
class SubManifold
{
public:
  using Coordinates = Eigen::Vector<Scalar<M>, Eigen::Dynamic>;

  SubManifold() : SubManifold(::smooth::Default<M>(Dof<M> == Eigen::Dynamic ? 0 : Dof<M>)) {}

  /// @brief Start at the origin with zero reduced coordinates.
  explicit SubManifold(M origin, Eigen::VectorXi fixed_dims = {})
      : m_origin(std::move(origin), std::move(fixed_dims)), m_u(Coordinates::Zero(m_origin.dof()))
  {}

  /// @brief Evaluate the current ambient value at the stored coordinates.
  M m() const { return m_origin.retract(m_u); }

  /// @brief Right Jacobian of m() with respect to u, the free columns of dr_exp(Pu).
  Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> dr_m() const
    requires LieGroup<M>
  {
    if constexpr (IsCommutative<M>) { return m_origin.dr_m(); }
    if (dof() == 0) { return m_origin.dr_m(); }
    if (fixed_dims().size() == 0) { return ::smooth::dr_exp<M>(m_u); }

    const auto full = ::smooth::dr_exp<M>(m_origin.expand(m_u));
    Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> J(full.rows(), dof());
    m_origin.for_each_free([&](Eigen::Index i, Eigen::Index j) { J.col(j) = full.col(i); });
    return J;
  }

  /// @brief Fixed origin of the parameterization.
  const M & m0() const { return m_origin.m(); }

  /// @brief Reduced coordinates in the tangent at the origin.
  const Coordinates & coordinates() const { return m_u; }

  /// @brief Sorted, unique indices fixed at zero in the origin tangent.
  const Eigen::VectorXi & fixed_dims() const { return m_origin.fixed_dims(); }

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
  MaskedManifold<M> m_origin;
  Coordinates m_u;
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
