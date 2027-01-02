// Copyright (C) 2027 Petter Nilsson. MIT License.

#include <gtest/gtest.h>

#include "smooth/format.hpp"

TEST(Format, Default)
{
  EXPECT_EQ(std::format("{}", smooth::SO2d::Identity()), "0");
  EXPECT_EQ(std::format("{}", smooth::SO3f::Identity()), "[1, 0, 0, 0]");
  EXPECT_EQ(std::format("{}", smooth::SE2f::Identity()), "r2: [0, 0], so2: 0");
  EXPECT_EQ(std::format("{}", smooth::SE3d::Identity()), "r3: [0, 0, 0], so3: [1, 0, 0, 0]");
}

TEST(Format, ScalarSpecifiers)
{
  auto g = smooth::SE3d::Identity();
  g.r3() << 1.25, -2., 3.;
  g.so3().quat() = Eigen::Quaterniond(0., 1., 0., 0.);
  EXPECT_EQ(std::format("{:.2f}", g), "r3: [1.25, -2.00, 3.00], so3: [0.00, 1.00, 0.00, 0.00]");
  EXPECT_EQ(std::format("angle {:+.{}f}", smooth::SO2f(0.5f), 2), "angle +0.50");
}
