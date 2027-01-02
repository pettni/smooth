// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <Eigen/Core>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

static constexpr double eps2 = 1e-8;

namespace detail {

// Construct storage before the map that refers to it.
template<class Vector>
struct VectorStorage
{
  Vector buffer;
};

// Borrow contiguous vectors and evaluate other inputs once. Letting Eigen::Ref
// own the expression can lose the first float coefficient with Eigen 3.4 and GCC 16.
template<class Vector>
class VectorInput : private VectorStorage<Vector>, public Eigen::Map<const Vector>
{
  using Map = Eigen::Map<const Vector>;

public:
  template<class Derived>
    requires(
      Derived::IsVectorAtCompileTime != 0 && (Derived::Flags & Eigen::DirectAccessBit) != 0
      && Derived::InnerStrideAtCompileTime == 1)
  VectorInput(const Eigen::MatrixBase<Derived> & a) : Map(a.derived().data(), a.size())
  { EIGEN_STATIC_ASSERT_SAME_VECTOR_SIZE(Vector, Derived) }

  template<class Derived>
  VectorInput(const Eigen::MatrixBase<Derived> & a) : VectorStorage<Vector>{a}, Map(this->buffer.data(), a.size())
  {}

  // Copying the map would leave it pointing at the original buffer.
  VectorInput(const VectorInput &) = delete;
};

template<typename Scalar, int N>
using VectorRef = const VectorInput<Eigen::Vector<Scalar, N>> &;

}  // namespace detail

#define SMOOTH_DEFINE_REFS                                                      \
  using GRefIn  = detail::VectorRef<Scalar, RepSize>;                           \
  using GRefOut = Eigen::Ref<Eigen::Matrix<Scalar, RepSize, 1>>;                \
                                                                                \
  using TRefIn  = detail::VectorRef<Scalar, Dof>;                               \
  using TRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dof, 1>>;                    \
                                                                                \
  using TMapRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dof, Dof>>;               \
                                                                                \
  using THessRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dof, Dof * Dof>>;        \
                                                                                \
  using MRefIn  = const Eigen::Ref<const Eigen::Matrix<Scalar, Dim, Dim>> &;    \
  using MRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dim, Dim>>;                  \
                                                                                \
  static_assert(true)

SMOOTH_END_NAMESPACE
