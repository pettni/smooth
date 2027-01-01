// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <type_traits>

#include <Eigen/Core>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

static constexpr double eps2 = 1e-8;

namespace detail {

// Eigen 3.4 can store the first float of an evaluated expression in the tail padding
// of Ref's base. GCC 16 can discard that store when Ref reconstructs the base.
// Bind float expressions to a concrete vector so its storage is independent of Ref.
template<typename Scalar, int N>
using TangentInput = std::conditional_t<
  std::is_same_v<Scalar, float>,
  const Eigen::Vector<Scalar, N> &,
  const Eigen::Ref<const Eigen::Vector<Scalar, N>> &>;

}  // namespace detail

#define SMOOTH_DEFINE_REFS                                                      \
  using GRefIn  = const Eigen::Ref<const Eigen::Matrix<Scalar, RepSize, 1>> &;  \
  using GRefOut = Eigen::Ref<Eigen::Matrix<Scalar, RepSize, 1>>;                \
                                                                                \
  using TRefIn  = detail::TangentInput<Scalar, Dof>;                            \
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
