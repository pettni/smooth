// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <utility>

#include "smooth/concepts/manifold.hpp"

SMOOTH_BEGIN_NAMESPACE

/**
 * @brief A Submanifold is a subspace of a manifold defined by an origin m0 and a tangent subspace.
 */
template<Manifold M>
class SubManifold
{
public:
  /**
   * @brief Construct with full tangent space.
   */
  SubManifold() : SubManifold(traits::man<M>::Default(), traits::man<M>::Default()) {}

  /**
   * @brief Create a sub-manifold of M defined as
   * \[
   *      x \in M : x = x0 \oplus \sum_k \alpha_k e_{i_k},  \alpha_k \in R
   * \]
   * where the indices i_k run over the free tangent dimensions.
   *
   * @param m0 reference point
   * @param m current value
   * @param fixed_dims tangent indices held fixed, in any order. Repeated indices count once.
   *
   * @note Binary operations require that both instances
   *       have identical reference points and fixed dimensions.
   */
  SubManifold(const M & m0, const M & m, Eigen::Ref<const Eigen::VectorXi> fixed_dims = Eigen::VectorXi::Zero(0))
      : m_m0(m0), m_m(m), m_fixed_dims(fixed_dims)
  {
    [[maybe_unused]] const auto in_range_pred = [&](auto x) { return x >= 0 && x < ::smooth::dof(m_m0); };
    assert(std::ranges::all_of(fixed_dims, in_range_pred));
    if (m_fixed_dims.size() > 1) {
      std::sort(m_fixed_dims.begin(), m_fixed_dims.end());
      const auto end = std::unique(m_fixed_dims.begin(), m_fixed_dims.end());
      if (end != m_fixed_dims.end()) { m_fixed_dims.conservativeResize(end - m_fixed_dims.begin()); }
    }
  }

  /**
   * @brief As above, but with m = m0.
   */
  SubManifold(const M & m0, Eigen::Ref<const Eigen::VectorXi> fixed_dims) : SubManifold(m0, m0, fixed_dims) {}

  /// @brief Access value in embedded space
  const M & m() const { return m_m; }

  /// @brief Access origin in embedded space
  const M & m0() const { return m_m0; }

  /// @brief Access sorted, unique fixed dimensions
  const Eigen::VectorXi & fixed_dims() const { return m_fixed_dims; }

  /// @brief Degrees of freedom
  Eigen::Index dof() const { return ::smooth::dof(m_m0) - m_fixed_dims.size(); }

  /// @brief Right-plus
  template<typename Derived>
  SubManifold<M> rplus(const Eigen::MatrixBase<Derived> & a) const
  {
    assert(dof() == a.size());
    // A statically smaller tangent always needs to be expanded.
    if constexpr (Dof<M> == Eigen::Dynamic || Derived::SizeAtCompileTime == Eigen::Dynamic ||
                  Derived::SizeAtCompileTime == Dof<M>) {
      if (m_fixed_dims.size() == 0) { return SubManifold(*this, traits::man<M>::rplus(m_m, a)); }
    }

    Tangent<M> full = Tangent<M>::Zero(::smooth::dof(m_m0));
    for_each_free([&](Eigen::Index i, Eigen::Index j) { full(i) = a(j); });
    return SubManifold(*this, traits::man<M>::rplus(m_m, full));
  }

  /// @brief Right-minus
  Eigen::Vector<typename traits::man<M>::Scalar, -1> rminus(const SubManifold<M> & other) const
  {
    assert(m_fixed_dims.isApprox(other.fixed_dims()));
    assert(m_m0.isApprox(other.m0()));

    if (m_fixed_dims.size() == 0) { return traits::man<M>::rminus(m_m, other.m()); }
    const Tangent<M> full = traits::man<M>::rminus(m_m, other.m());

    Eigen::Vector<typename traits::man<M>::Scalar, -1> ret(dof());
    for_each_free([&](Eigen::Index i, Eigen::Index j) { ret(j) = full(i); });
    return ret;
  }

private:
  M m_m0{};
  M m_m{};
  Eigen::VectorXi m_fixed_dims{};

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

  // An update keeps the origin and the already sorted constraints.
  SubManifold(const SubManifold & from, M && value)
      : m_m0(from.m_m0), m_m(std::move(value)), m_fixed_dims(from.m_fixed_dims)
  {}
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
    Eigen::VectorXi fixed_dims = Eigen::VectorXi::Zero(0);
    return PlainObject(man<M>::Default(dof));
  }

  template<typename NewScalar>
  static inline CastT<NewScalar> cast(const PlainObject & m)
  {
    return CastT<NewScalar>(
      man<M>::template cast<NewScalar>(m.m()), man<M>::template cast<NewScalar>(m.m0()), m.fixed_dims());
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
