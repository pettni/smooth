// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#include <gtest/gtest.h>

#include "smooth/so3.hpp"
#include "smooth/spline/fit.hpp"

TEST(SplineFit, MinimumAccelerationUnequalDurations)
{
  const std::vector<double> dt{1, 2}, dx{1, 0};
  // Minimizing squared acceleration with C1 continuity gives the natural cubic.
  // Its interior slope is (2 * 1 + 1 * 0) / (1 + 2) = 2/3.
  const auto a = smooth::fit_spline_1d(dt, dx, smooth::spline_specs::MinDerivative<double, 3, 2, 1>{});
  EXPECT_NEAR(3 * (a(3) - a(2)) / dt[0], 2. / 3., 1e-5);
  EXPECT_NEAR(3 * (a(5) - a(4)) / dt[1], 2. / 3., 1e-5);
}

TEST(SplineFit, MinJerk5)
{
  static constexpr auto K = 5;

  std::vector<double> dtvec{1.5};
  std::vector<double> dxvec{2.5};

  smooth::spline_specs::MinDerivative<double, K, 3> ss{};
  const auto alpha = smooth::fit_spline_1d(dtvec, dxvec, ss);

  constexpr auto Ms = smooth::polynomial_basis<smooth::PolynomialBasis::Bernstein, K>();
  Eigen::MatrixXd M = Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(Ms[0].data(), K + 1, K + 1);

  Eigen::VectorXd mon_coefs = M * alpha;

  ASSERT_NEAR(mon_coefs(0), 0, 1e-5);
  ASSERT_NEAR(mon_coefs(1), 0, 1e-5);
  ASSERT_NEAR(mon_coefs(2), 0, 1e-5);
  ASSERT_NEAR(mon_coefs(3), dxvec[0] * 10, 1e-5);
  ASSERT_NEAR(mon_coefs(4), -dxvec[0] * 15, 1e-5);
  ASSERT_NEAR(mon_coefs(5), dxvec[0] * 6, 1e-5);
}

TEST(SplineFit, MinJerk6)
{
  static constexpr auto K = 6;

  std::vector<double> dtvec{1.5};
  std::vector<double> dxvec{2.5};

  smooth::spline_specs::MinDerivative<double, K, 3> ss{};
  const auto alpha = smooth::fit_spline_1d(dtvec, dxvec, ss);

  constexpr auto Ms = smooth::polynomial_basis<smooth::PolynomialBasis::Bernstein, K>();
  Eigen::MatrixXd M = Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(Ms[0].data(), K + 1, K + 1);

  Eigen::VectorXd mon_coefs = M * alpha;

  ASSERT_NEAR(mon_coefs(0), 0, 1e-5);
  ASSERT_NEAR(mon_coefs(1), 0, 1e-5);
  ASSERT_NEAR(mon_coefs(2), 0, 1e-5);
  ASSERT_NEAR(mon_coefs(3), dxvec[0] * 10, 1e-5);
  ASSERT_NEAR(mon_coefs(4), -dxvec[0] * 15, 1e-5);
  ASSERT_NEAR(mon_coefs(5), dxvec[0] * 6, 1e-5);
  ASSERT_NEAR(mon_coefs(6), 0, 1e-5);
}

TEST(SplineFit, UnconstrainedSegments)
{
  const std::vector<double> ts{0, 2, 3};
  const std::vector<double> gs{3, 5, 1};
  const auto constant = smooth::fit_spline(ts, gs, smooth::spline_specs::PiecewiseConstant<double>{});
  const auto linear   = smooth::fit_spline(ts, gs, smooth::spline_specs::PiecewiseLinear<double>{});

  EXPECT_DOUBLE_EQ(constant(1.), 3.);
  EXPECT_DOUBLE_EQ(constant(2.), 5.);
  EXPECT_DOUBLE_EQ(constant(2.5), 5.);
  EXPECT_DOUBLE_EQ(linear(1.), 4.);
  EXPECT_DOUBLE_EQ(linear(2.5), 3.);
  EXPECT_DOUBLE_EQ(linear(3.), 1.);
}

TEST(SplineFit, Minimize)
{
  const std::vector<double> dtvec{1, 3};
  const std::vector<double> dxvec{0, 0};

  const auto alpha = smooth::fit_spline_1d(dtvec, dxvec, smooth::spline_specs::FixedDerCubic<double>{});
  ASSERT_LE(alpha.norm(), 1e-8);
}

TEST(SplineFit, PhysicalBoundaryDerivatives)
{
  const std::vector<double> ts{0, 2, 5}, gs{0, 1, 4};
  smooth::spline_specs::FixedDerCubic<double, 1, 2> spec;
  spec.left_values[0].x() = 1.5;
  spec.rght_values[0].x() = -2.;
  const auto spline = smooth::fit_spline(ts, gs, spec);

  smooth::Tangent<double> vel, acc;
  spline(0., vel, acc);
  EXPECT_NEAR(vel.x(), 1.5, 1e-12);
  spline(5., vel, acc);
  EXPECT_NEAR(acc.x(), -2., 1e-12);
}

TEST(SplineFit, Basic)
{
  std::vector<double> ts{0, 1, 1.5, 2, 3, 4};
  std::vector<smooth::SO3d> gs{
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
  };

  auto c = smooth::fit_spline(ts, gs, smooth::spline_specs::FixedDerCubic<smooth::SO3d>{});

  ASSERT_DOUBLE_EQ(c.t_min(), 0);
  ASSERT_DOUBLE_EQ(c.t_max(), 3);

  ASSERT_TRUE(c(-1.).isApprox(gs[0], 1e-6));
  ASSERT_TRUE(c(0.).isApprox(gs[0], 1e-6));
  ASSERT_TRUE(c(1.).isApprox(gs[1], 1e-6));
  ASSERT_TRUE(c(1.5).isApprox(gs[2], 1e-6));
  ASSERT_TRUE(c(2.).isApprox(gs[3], 1e-6));
  ASSERT_TRUE(c(3.).isApprox(gs[4], 1e-6));
  ASSERT_TRUE(c(4.).isApprox(gs[4], 1e-6));
}

TEST(SplineFit, BsplineResidualJacobian)
{
  using G = smooth::SO3d;
  std::vector<double> ts{0., 0.4, 1.2, 2.};
  std::vector<G> gs{G::Random(), G::Random(), G::Random(), G::Random()};
  smooth::detail::fit_bspline_objective<3, decltype(ts) &, decltype(gs) &> objective(ts, gs, 1.);
  std::vector<G> points(static_cast<std::size_t>(objective.NumPts));
  for (auto & g : points) { g = G::Random(); }

  const auto [residual, numerical] =
    smooth::diff::dr<1, smooth::diff::Type::Numerical>(objective, smooth::wrt(points));
  const auto [value, analytic] =
    smooth::diff::dr<1, smooth::diff::Type::Analytic>(objective, smooth::wrt(points));
  EXPECT_TRUE(value.isApprox(residual));
  EXPECT_TRUE(analytic.isApprox(objective.jacobian(points)));
  EXPECT_TRUE(residual.isApprox(objective(points)));
  EXPECT_TRUE(Eigen::MatrixXd(objective.jacobian(points)).isApprox(numerical, 1e-5));
}

TEST(SplineFit, Bspline)
{
  std::vector<double> tt;
  std::vector<smooth::SO3d> gg;

  tt.push_back(2);
  tt.push_back(2.5);
  tt.push_back(3.5);
  tt.push_back(4.5);
  tt.push_back(5.5);
  tt.push_back(6);

  gg.push_back(smooth::SO3d::Random());
  gg.push_back(smooth::SO3d::Random());
  gg.push_back(smooth::SO3d::Random());
  gg.push_back(smooth::SO3d::Random());
  gg.push_back(smooth::SO3d::Random());
  gg.push_back(smooth::SO3d::Random());

  auto spline = smooth::fit_bspline<3>(tt, gg, 1);

  ASSERT_NEAR(spline.t_min(), 2, 1e-6);
  ASSERT_GE(spline.t_max(), 6);
}

TEST(SplineFit, BsplinePairedSamples)
{
  const std::vector<double> values{1., 2., 3., 4.};
  std::vector<double> times{0., 1., 2., 3.};
  const auto reference = smooth::fit_bspline<3>(times, values, 1.);
  times.push_back(10.);
  const auto fitted = smooth::fit_bspline<3>(times, values, 1.);
  EXPECT_EQ(fitted.t_max(), reference.t_max());
  EXPECT_EQ(fitted.ctrl_pts(), reference.ctrl_pts());
}

TEST(SplineFit, BsplineDecimalKnot)
{
  const std::vector<double> ts{0, .1, .2, .3, .4, .5};
  const auto spline = smooth::fit_bspline<3>(ts, ts, .1);

  // The final sample starts at control point 5 and needs four points.
  EXPECT_EQ(spline.ctrl_pts().size(), 9u);
  EXPECT_NEAR(spline(ts.back()), ts.back(), 1e-3);
}

TEST(SplineFit, VectorBoundaryConditions)
{
  const std::vector<double> ts{0, 2, 3};
  const std::vector<Eigen::Vector2d> gs{{1, 2}, {3, -1}, {0, 4}};
  smooth::spline_specs::FixedDerCubic<Eigen::Vector2d, 1> spec;
  spec.left_values[0] << 1., -2.;
  spec.rght_values[0] << -3., 4.;
  const auto path = smooth::fit_spline(ts, gs, spec);

  Eigen::Vector2d vel;
  EXPECT_TRUE(path(0., vel).isApprox(gs.front()));
  EXPECT_TRUE(vel.isApprox(spec.left_values[0]));
  EXPECT_TRUE(path(2.).isApprox(gs[1]));
  EXPECT_TRUE(path(3., vel).isApprox(gs.back()));
  EXPECT_TRUE(vel.isApprox(spec.rght_values[0]));
}

TEST(SplineFit, VectorMinimumAcceleration)
{
  const std::vector<double> ts{0, 1, 3};
  const std::vector<Eigen::Vector2d> gs{{0, 0}, {1, -2}, {1, 4}};
  const auto path = smooth::fit_spline(ts, gs, smooth::spline_specs::MinDerivative<Eigen::Vector2d, 3, 2, 1>{});
  Eigen::Vector2d vel;
  EXPECT_TRUE(path(1., vel).isApprox(gs[1]));
  EXPECT_NEAR(vel.x(), 2. / 3., 1e-5);
  EXPECT_NEAR(vel.y(), -1. / 3., 1e-5);
}
