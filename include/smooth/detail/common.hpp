// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <Eigen/Core>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

static constexpr double eps2 = 1e-8;

namespace detail {

// Construct storage before the map that refers to it.
template<class Vector>
struct TangentStorage
{
  Vector buffer;
};

// Borrow contiguous vectors and evaluate other inputs once. Letting Eigen::Ref
// own the expression can lose the first float coefficient with Eigen 3.4 and GCC 16.
template<class Vector>
class TangentInput : private TangentStorage<Vector>, public Eigen::Map<const Vector>
{
  using Map = Eigen::Map<const Vector>;

public:
  template<class Derived>
    requires(
      Derived::IsVectorAtCompileTime != 0 && (Derived::Flags & Eigen::DirectAccessBit) != 0
      && Derived::InnerStrideAtCompileTime == 1)
  TangentInput(const Eigen::MatrixBase<Derived> & a) : Map(a.derived().data(), a.size())
  { EIGEN_STATIC_ASSERT_SAME_VECTOR_SIZE(Vector, Derived) }

  template<class Derived>
  TangentInput(const Eigen::MatrixBase<Derived> & a) : TangentStorage<Vector>{a}, Map(this->buffer.data(), a.size())
  {}

  // Copying the map would leave it pointing at the original buffer.
  TangentInput(const TangentInput &) = delete;
};

template<typename Scalar, int N>
using TangentRef = const TangentInput<Eigen::Vector<Scalar, N>> &;

}  // namespace detail

#define SMOOTH_DEFINE_REFS                                                      \
  using GRefIn  = const Eigen::Ref<const Eigen::Matrix<Scalar, RepSize, 1>> &;  \
  using GRefOut = Eigen::Ref<Eigen::Matrix<Scalar, RepSize, 1>>;                \
                                                                                \
  using TRefIn  = detail::TangentRef<Scalar, Dof>;                              \
  using TRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dof, 1>>;                    \
                                                                                \
  using TMapRefIn  = const Eigen::Ref<const Eigen::Matrix<Scalar, Dof, Dof>> &; \
  using TMapRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dof, Dof>>;               \
                                                                                \
  using THessRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dof, Dof * Dof>>;        \
                                                                                \
  using MRefIn  = const Eigen::Ref<const Eigen::Matrix<Scalar, Dim, Dim>> &;    \
  using MRefOut = Eigen::Ref<Eigen::Matrix<Scalar, Dim, Dim>>;                  \
                                                                                \
  static_assert(true)

SMOOTH_END_NAMESPACE
