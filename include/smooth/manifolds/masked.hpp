// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <cassert>
#include <utility>

#include "smooth/concepts/manifold.hpp"

SMOOTH_BEGIN_NAMESPACE

/**
 * @brief Restrict updates of a manifold value to selected tangent coordinates.
 *
 * Right-plus inserts zeros at the fixed indices in the tangent at the current
 * value. Right-minus drops those indices from the ambient difference. On a Lie
 * group, composing allowed steps can produce a net displacement along a fixed
 * direction. The constraint applies to each step individually.
 */
template<Manifold M>
class MaskedManifold
{
public:
  /// @brief Construct an unconstrained default value.
  MaskedManifold() : MaskedManifold(::smooth::Default<M>(Dof<M> == Eigen::Dynamic ? 0 : Dof<M>)) {}

  /// @param m Current value in the ambient manifold.
  /// @param fixed_dims Tangent indices held fixed, in any order. Repeated indices count once.
  explicit MaskedManifold(M m, Eigen::VectorXi fixed_dims = {})
      : m_m(std::move(m)), m_fixed_dims(std::move(fixed_dims))
  {
    [[maybe_unused]] const auto in_range_pred = [&](auto x) { return x >= 0 && x < ::smooth::dof(m_m); };
    assert(std::ranges::all_of(m_fixed_dims, in_range_pred));
    if (m_fixed_dims.size() > 1) {
      std::sort(m_fixed_dims.begin(), m_fixed_dims.end());
      const auto end = std::unique(m_fixed_dims.begin(), m_fixed_dims.end());
      if (end != m_fixed_dims.end()) { m_fixed_dims.conservativeResize(end - m_fixed_dims.begin()); }
    }
  }

  /// @brief Current value in the ambient manifold.
  const M & m() const { return m_m; }

  /// @brief Access sorted, unique fixed dimensions
  const Eigen::VectorXi & fixed_dims() const { return m_fixed_dims; }

  /// @brief Degrees of freedom
  Eigen::Index dof() const { return ::smooth::dof(m_m) - m_fixed_dims.size(); }

  /// @brief Right Jacobian of m() with respect to a local step, i.e. the free columns of the identity.
  Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> dr_m() const
  {
    Eigen::Matrix<Scalar<M>, Dof<M>, Eigen::Dynamic> J(::smooth::dof(m_m), dof());
    J.setZero();
    for_each_free([&](Eigen::Index i, Eigen::Index j) { J(i, j) = Scalar<M>(1); });
    return J;
  }

  /// @brief Apply a reduced step and return the ambient value without copying the mask.
  template<typename Derived>
  M retract(const Eigen::MatrixBase<Derived> & a) const
  {
    assert(dof() == a.size());
    // A statically smaller tangent always needs to be expanded.
    if constexpr (Dof<M> == Eigen::Dynamic || Derived::SizeAtCompileTime == Eigen::Dynamic ||
                  Derived::SizeAtCompileTime == Dof<M>) {
      if (m_fixed_dims.size() == 0) { return ::smooth::rplus(m_m, a); }
    }

    return ::smooth::rplus(m_m, expand(a));
  }

  /// @brief Right-plus
  template<typename Derived>
  MaskedManifold rplus(const Eigen::MatrixBase<Derived> & a) const
  {
    return MaskedManifold(*this, retract(a));
  }

  /// @brief Right-minus
  Eigen::Vector<typename traits::man<M>::Scalar, -1> rminus(const MaskedManifold<M> & other) const
  {
    assert(dof() == other.dof());
    assert(m_fixed_dims == other.fixed_dims());

    if (m_fixed_dims.size() == 0) { return traits::man<M>::rminus(m_m, other.m()); }
    const Tangent<M> full = traits::man<M>::rminus(m_m, other.m());

    Eigen::Vector<typename traits::man<M>::Scalar, -1> ret(dof());
    for_each_free([&](Eigen::Index i, Eigen::Index j) { ret(j) = full(i); });
    return ret;
  }

private:
  M m_m{};
  Eigen::VectorXi m_fixed_dims{};

  template<Manifold>
  friend class SubManifold;

  Tangent<M> expand(const auto & a) const
  {
    Tangent<M> full = Tangent<M>::Zero(::smooth::dof(m_m));
    for_each_free([&](Eigen::Index i, Eigen::Index j) { full(i) = a(j); });
    return full;
  }

  // Map each free coordinate in the full tangent to its reduced index.
  void for_each_free(auto visit) const
  {
    Eigen::Index fixed = 0;
    const auto n       = ::smooth::dof(m_m);
    for (Eigen::Index i = 0; i < n; ++i) {
      if (fixed < m_fixed_dims.size() && m_fixed_dims(fixed) == i) {
        ++fixed;
      } else {
        visit(i, i - fixed);
      }
    }
  }

  // An update keeps the already sorted constraints.
  MaskedManifold(const MaskedManifold & from, M && value) : m_m(std::move(value)), m_fixed_dims(from.m_fixed_dims) {}
};

namespace traits {

/// @brief Manifold specialization for MaskedManifold
template<Manifold M>
struct man<MaskedManifold<M>>
{
  using Scalar      = man<M>::Scalar;
  using PlainObject = MaskedManifold<M>;
  template<typename NewScalar>
  using CastT = MaskedManifold<typename man<M>::template CastT<NewScalar>>;

  static constexpr int Dof = -1;

  static inline Eigen::Index dof(const PlainObject & m) { return m.dof(); }

  static inline PlainObject Default(Eigen::Index dof) { return PlainObject(man<M>::Default(dof)); }

  template<typename NewScalar>
  static inline CastT<NewScalar> cast(const PlainObject & m)
  {
    return CastT<NewScalar>(man<M>::template cast<NewScalar>(m.m()), m.fixed_dims());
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
