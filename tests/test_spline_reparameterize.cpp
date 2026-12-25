// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#include <gtest/gtest.h>

#include "smooth/se2.hpp"
#include "smooth/spline/reparameterize.hpp"
#include "smooth/spline/spline.hpp"

TEST(Spline, ReuseLinearProgramWorkspace)
{
  lp2d::detail::Workspace work;
  for (double bound : {1., 3., 0.5}) {
    const std::array<std::array<double, 3>, 4> rows{{{1, 0, bound}, {-1, 0, 0}, {0, 1, 2}, {0, -1, 0}}};
    const auto [x, y, status] = lp2d::detail::solve_with_workspace(-1, -1, rows, work);
    ASSERT_EQ(status, lp2d::Status::Optimal);
    EXPECT_NEAR(x, bound, 1e-12);
    EXPECT_NEAR(y, 2., 1e-12);
    EXPECT_EQ(lp2d::solve(-1, -1, rows), std::make_tuple(x, y, status));
  }
}

TEST(Spline, Reparameterize)
{
  smooth::CubicSpline<smooth::SE2d> c;
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(1, 0, 0));
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(1, 0, 1));
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(1, 0, 0));

  Eigen::Vector3d vmax(1, 1, 1), amax(1, 1, 1);

  auto sfun = smooth::reparameterize_spline(c, -vmax, vmax, -amax, amax, 1, 1);

  ASSERT_EQ(sfun(0.), 0);
  ASSERT_GE(sfun(sfun.t_max() + 1e-6), c.t_max());

  for (double t = 0; t < sfun.t_max(); t += 0.1) {
    Eigen::Matrix<double, 1, 1> ds, d2s;
    double s = sfun(t, ds, d2s);

    Eigen::Vector3d vel, acc;
    c(s, vel, acc);

    Eigen::Vector3d repar_vel = vel * ds(0);
    Eigen::Vector3d repar_acc = vel * d2s(0) + acc * ds(0) * ds(0);

    ASSERT_GE((vmax - repar_vel).minCoeff(), -0.05);
    ASSERT_GE((repar_vel + vmax).minCoeff(), -0.05);

    ASSERT_GE((amax - repar_acc).minCoeff(), -0.05);
    ASSERT_GE((repar_acc + amax).minCoeff(), -0.05);
  }
}

TEST(Spline, ReparameterizeRev)
{
  smooth::CubicSpline<smooth::SE2d> c;
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(-1, 0, 0));
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(-1, 0, -1));
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(-1, 0, 0));

  Eigen::Vector3d vmax(1, 1, 1), amax(1, 1, 1);

  auto sfun = smooth::reparameterize_spline(c, -vmax, vmax, -amax, amax, 1, 1);

  ASSERT_EQ(sfun(0.), 0);
  ASSERT_GE(sfun(sfun.t_max() + 1e-6), c.t_max());

  for (double t = 0; t < sfun.t_max(); t += 0.1) {
    Eigen::Matrix<double, 1, 1> ds, d2s;
    double s = sfun(t, ds, d2s);

    Eigen::Vector3d vel, acc;
    c(s, vel, acc);

    Eigen::Vector3d repar_vel = vel * ds(0);
    Eigen::Vector3d repar_acc = vel * d2s(0) + acc * ds(0) * ds(0);

    ASSERT_GE((vmax - repar_vel).minCoeff(), -0.05);
    ASSERT_GE((repar_vel + vmax).minCoeff(), -0.05);

    ASSERT_GE((amax - repar_acc).minCoeff(), -0.05);
    ASSERT_GE((repar_acc + amax).minCoeff(), -0.05);
  }
}

TEST(Spline, ReparameterizeZero)
{
  smooth::CubicSpline<smooth::SE2d> c;
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(0, 0, 0));

  Eigen::Vector3d vmax(0.5, 0.2, 0.2), amax(1, 0.05, 0.1);

  auto sfun = smooth::reparameterize_spline(c, -vmax, vmax, -amax, amax, 1, 1);

  ASSERT_GE(sfun(sfun.t_max() + 1e-6), c.t_max());

  for (double t = 0; t < sfun.t_max(); t += 0.1) {
    Eigen::Matrix<double, 1, 1> ds, d2s;
    double s = sfun(t, ds, d2s);

    Eigen::Vector3d vel, acc;
    c(s, vel, acc);

    Eigen::Vector3d repar_vel = vel * ds(0);
    Eigen::Vector3d repar_acc = vel * d2s(0) + acc * ds(0) * ds(0);

    ASSERT_GE((vmax - repar_vel).minCoeff(), -0.05);
    ASSERT_GE((repar_vel + vmax).minCoeff(), -0.05);

    ASSERT_GE((amax - repar_acc).minCoeff(), -0.05);
    ASSERT_GE((repar_acc + amax).minCoeff(), -0.05);
  }
}

TEST(Spline, ReparameterizeZeroMiddle)
{
  smooth::CubicSpline<smooth::SE2d> c;
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(1, 0, 0));
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(0, 0, 0));
  c += smooth::CubicSpline<smooth::SE2d>::ConstantVelocity(Eigen::Vector3d(1, 0, 0));

  Eigen::Vector3d vmax(0.5, 0.2, 0.2), amax(1, 0.05, 0.1);

  auto sfun = smooth::reparameterize_spline(c, -vmax, vmax, -amax, amax, 1, 1);

  ASSERT_EQ(sfun(0.), 0);
  ASSERT_GE(sfun(sfun.t_max() + 1e-6), c.t_max());

  for (double t = 0; t < sfun.t_max(); t += 0.1) {
    Eigen::Matrix<double, 1, 1> ds, d2s;
    double s = sfun(t, ds, d2s);

    Eigen::Vector3d vel, acc;
    c(s, vel, acc);

    Eigen::Vector3d repar_vel = vel * ds(0);
    Eigen::Vector3d repar_acc = vel * d2s(0) + acc * ds(0) * ds(0);

    ASSERT_GE((vmax - repar_vel).minCoeff(), -0.05);
    ASSERT_GE((repar_vel + vmax).minCoeff(), -0.05);

    ASSERT_GE((amax - repar_acc).minCoeff(), -0.05);
    ASSERT_GE((repar_acc + amax).minCoeff(), -0.05);
  }
}

TEST(Spline, ReparameterizeTurnInPlace)
{
  smooth::CubicSpline<smooth::SE2d> c;
  c += smooth::CubicSpline<smooth::SE2d>::FixedCubic(
    smooth::SE2d(smooth::SO2d(M_PI), Eigen::Vector2d::Zero()), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  c += smooth::CubicSpline<smooth::SE2d>::FixedCubic(
    smooth::SE2d(smooth::SO2d(0), Eigen::Vector2d(1, 0)), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
  c += smooth::CubicSpline<smooth::SE2d>::FixedCubic(
    smooth::SE2d(smooth::SO2d(-M_PI), Eigen::Vector2d::Zero()), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());

  Eigen::Vector3d vmin(-2, -1, -1);
  Eigen::Vector3d vmax(3, 1, 1);
  Eigen::Vector3d amin(-0.5, -1, -1);
  Eigen::Vector3d amax(1, 1, 1);

  auto sfun = smooth::reparameterize_spline(c, vmin, vmax, amin, amax, 0, 0);

  ASSERT_GE(sfun(sfun.t_max() + 1e-6), c.t_max());

  // c is non-smooth, so we just check velocity constraint..
  for (double t = 0.05; t + 0.05 < sfun.t_max(); t += 0.1) {
    Eigen::Matrix<double, 1, 1> ds;
    double s = sfun(t, ds);

    Eigen::Vector3d vel;
    c(s, vel);

    Eigen::Vector3d repar_vel = vel * ds(0);

    ASSERT_GE((repar_vel - vmin).minCoeff(), -0.05);
    ASSERT_GE((vmax - repar_vel).minCoeff(), -0.05);
  }
}

TEST(Spline, ReparameterizeTerminalSpeed)
{
  using V = smooth::Tangent<double>;
  const V vmax{0.25}, amax{1000};
  for (double direction : {-1., 1.}) {
    auto path = smooth::CubicSpline<double>::ConstantVelocity(V{direction});
    auto s    = smooth::reparameterize_spline(path, -vmax, vmax, -amax, amax, 0, 1);
    V ds;
    EXPECT_NEAR(s(s.t_max(), ds), 1., 1e-10);
    EXPECT_NEAR(ds(0), 0.25, 1e-10);
  }
}
