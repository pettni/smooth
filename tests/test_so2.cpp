// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#include <gtest/gtest.h>

#include "smooth/so2.hpp"
#include "smooth/so3.hpp"

// Inlining can hide the lost first coefficient in Eigen 3.4 with GCC 16.
static EIGEN_DONT_INLINE Eigen::Matrix2f rotation_matrix(smooth::SO2Impl<float>::GRefIn g)
{
  Eigen::Matrix2f rotation;
  smooth::SO2Impl<float>::matrix(g, rotation);
  return rotation;
}

TEST(SO2, GroupInputStorage)
{
  using Impl = smooth::SO2Impl<float>;
  const Eigen::Vector2f coeffs(1.f, 0.f);
  Impl::GRefIn borrowed = coeffs;
  EXPECT_EQ(borrowed.data(), coeffs.data());

  const auto rotation = rotation_matrix(-coeffs);
  EXPECT_EQ(rotation(1, 0), -1.f);
  EXPECT_EQ(rotation(0, 1), 1.f);
}

TEST(SO2, Angle)
{
  for (auto i = 0; i != 5; ++i) {
    const auto g1 = smooth::SO2d::Random();
    const auto g2 = smooth::SO2d::Random();
    {
      smooth::SO2d g_prod(g1.angle() + g2.angle());

      ASSERT_TRUE(g_prod.isApprox(g1 * g2));
      ASSERT_LE(g1.angle(), M_PI);
      ASSERT_GE(g1.angle(), -M_PI);
    }
    {
      smooth::SO2d g_prod(g1.angle_cw() + g2.angle_cw());

      ASSERT_TRUE(g_prod.isApprox(g1 * g2));
      ASSERT_LE(g1.angle_cw(), 0);
      ASSERT_GE(g1.angle_cw(), -2. * M_PI);
    }
    {
      smooth::SO2d g_prod(g1.angle_ccw() + g2.angle_ccw());

      ASSERT_TRUE(g_prod.isApprox(g1 * g2));
      ASSERT_LE(g1.angle_ccw(), 2. * M_PI);
      ASSERT_GE(g1.angle_ccw(), 0);
    }
  }
}

TEST(SO2, Complex)
{
  for (auto i = 0; i != 5; ++i) {
    const auto g1 = smooth::SO2d::Random();
    const auto g2 = smooth::SO2d::Random();

    smooth::SO2d g_prod(g1.u1() * g2.u1());

    ASSERT_TRUE(g_prod.isApprox(g1 * g2));
  }
}

TEST(SO2, Action)
{
  for (auto i = 0; i != 5; ++i) {
    const auto g1 = smooth::SO2d::Random();
    auto ex_rot   = g1 * Eigen::Vector2d::UnitX();
    auto ey_rot   = g1 * Eigen::Vector2d::UnitY();

    ASSERT_TRUE(ex_rot.isApprox(g1.matrix().col(0)));
    ASSERT_TRUE(ey_rot.isApprox(g1.matrix().col(1)));
  }
}

TEST(SO2, LiftProject)
{
  for (auto i = 0u; i != 5; ++i) {
    const smooth::SO2d g = smooth::SO2d::Random();
    const auto so3       = g.lift_so3();
    const auto so2       = so3.project_so2();

    ASSERT_TRUE(so2.isApprox(g, 1e-6));
  }
}
