// Copyright (C) 2027 Petter Nilsson. MIT License.

#include <array>

#include <gtest/gtest.h>

#include "smooth/optim.hpp"
#include "smooth/so3.hpp"

using namespace smooth;

TEST(BlockAccumulator, LocalViewsAndRows)
{
  BlockAccumulator out(5);
  Eigen::VectorXd r(5);
  r << 1., 2., -3., 4., 5.;
  Eigen::MatrixXd J     = Eigen::MatrixXd::Zero(5, 5);
  Eigen::MatrixXd local = Eigen::MatrixXd::Random(5, 4);
  const std::array<Eigen::Index, 3> cols{4, 0, 4};

  // Use strided views and reuse their storage immediately after adding.
  const auto A = local.block(1, 1, 2, 3);
  out.add(r.head(2), A, cols);
  J.col(4).head(2) = A.col(0) + A.col(2);
  J.col(0).head(2) = A.col(1);
  local.setZero();
  out.add_row(r[2], std::array{1., -2., 3.}, cols);
  J(2, 4) = 4.;
  J(2, 0) = -2.;
  out.add_row(r[3], {}, {});
  J.row(4).setRandom();
  out.add(r.tail<1>(), J.bottomRows<1>());

  EXPECT_EQ(out.rows(), r.size());
  EXPECT_NEAR(out.norm(), r.stableNorm(), 1e-14);
  EXPECT_TRUE(out.gradient().isApprox(J.transpose() * r));
  EXPECT_TRUE(Eigen::MatrixXd(out.hessian()).isApprox(J.transpose() * J));

  out.reset(2);
  EXPECT_EQ(out.rows(), 0);
  EXPECT_EQ(out.norm(), 0.);
  EXPECT_EQ(out.gradient().size(), 2);
  EXPECT_TRUE(out.gradient().isZero());
  EXPECT_TRUE(Eigen::MatrixXd(out.hessian()).isZero());
  out.add_row(3e200, {}, {});
  out.add_row(-4e200, {}, {});
  EXPECT_DOUBLE_EQ(out.norm(), 5e200);
}

TEST(BlockModel, DampingAndPrediction)
{
  // One empty column, overlapping row support, and a nearly dependent column.
  Eigen::MatrixXd J = Eigen::MatrixXd::Random(12, 5);
  J.col(2).setZero();
  J.col(4)                = J.col(0) + 1e-9 * J.col(1);
  const Eigen::VectorXd r = Eigen::VectorXd::Random(J.rows());
  struct Objective
  {
    const Eigen::MatrixXd & A;
    const Eigen::VectorXd & b;
    void linearize(BlockAccumulator & out, const Eigen::VectorXd &) const { out.add(b, A); }
  } f{J, r};

  Eigen::VectorXd x = Eigen::VectorXd::Zero(J.cols());
  auto args         = wrt(x);
  detail::BlockModel::Workspace workspace;
  detail::BlockModel model(workspace, f, args);
  const Eigen::VectorXd d = model.diagonal().cwiseSqrt().cwiseMax(1e-6);
  for (double lambda : {1., 1e20, 0.1}) {
    const auto dx = model.solve(d, lambda);
    EXPECT_TRUE(dx.isApprox(solve_linear_ldlt(J, d, r, lambda), 1e-11));
    EXPECT_NEAR(model.prediction(dx), 1. - (r + J * dx).squaredNorm() / r.squaredNorm(), 1e-13);
  }
}

TEST(BlockModel, ReuseAfterRejection)
{
  struct Objective
  {
    int trials = 0, updates = 0;
    Eigen::Vector2d operator()(double x, double y)
    {
      ++trials;
      return {x * x - 2., y - 1.};
    }
    void linearize(BlockAccumulator & out, double x, double y)
    {
      ++updates;
      out.add_row(x * x - 2., std::array{2. * x}, std::array<Eigen::Index, 1>{0});
      out.add_row(y - 1., std::array{1.}, std::array<Eigen::Index, 1>{1});
    }
  } f;

  double x = 0.01, y = 0.;
  int callbacks     = 0;
  auto cb           = [&](double, double) { ++callbacks; };
  auto blocks       = block_objective(f);
  const auto result = minimize<diff::Type::Analytic>(blocks, wrt(x, y), cb, MinimizeOptions{});
  EXPECT_NEAR(x, std::sqrt(2.), 1e-6);
  EXPECT_NEAR(y, 1., 1e-6);
  EXPECT_GT(f.trials, f.updates);
  EXPECT_EQ(f.updates, callbacks - 1);
  EXPECT_EQ(f.trials, static_cast<int>(result.iter));
}

TEST(BlockModel, LocalDifferentiation)
{
  struct Objective
  {
    Eigen::Vector<double, 6> operator()(const SO3d & a, const SO3d & b) const
    {
      Eigen::Vector<double, 6> r;
      r << a.log(), b - a;
      return r;
    }
    void linearize(BlockAccumulator & out, const SO3d & a, const SO3d & b) const
    {
      auto [r, A] = diff::dr<1, diff::Type::Numerical>([](const SO3d & g) { return g.log(); }, wrt(a));
      out.add(r, A, std::array<Eigen::Index, 3>{0, 1, 2});
      auto [s, B] = diff::dr<1, diff::Type::Numerical>([](const SO3d & x, const SO3d & y) { return y - x; }, wrt(a, b));
      out.add(s, B);
    }
  };
  const Objective f;
  SO3d a = SO3d::exp(Eigen::Vector3d(.1, .3, .2)), b = SO3d::Identity();
  minimize(block_objective(f), wrt(a, b));
  EXPECT_LT(a.log().norm(), 1e-6);
  EXPECT_LT(b.log().norm(), 1e-6);
}

TEST(BlockAccumulator, CoalesceBeforeSquaring)
{
  BlockAccumulator out(1);
  out.add_row(1., std::array{1e8, -99999999.}, std::array<Eigen::Index, 2>{0, 0});
  EXPECT_EQ(out.gradient()[0], 1.);
  EXPECT_EQ(Eigen::MatrixXd(out.hessian())(0, 0), 1.);
}

TEST(BlockModel, StationaryAtNormResolution)
{
  struct Objective
  {
    int trials = 0;
    Eigen::VectorXd operator()(double x)
    {
      ++trials;
      Eigen::VectorXd r = Eigen::VectorXd::Zero(1002);
      r[0]              = 1.;
      r[1001]           = 1e-8 + x;
      return r;
    }
    void linearize(BlockAccumulator & out, double x) const
    {
      out.add_row(1., {}, {});
      for (int i = 0; i < 1000; ++i) { out.add_row(0., {}, {}); }
      out.add_row(1e-8 + x, std::array{1.}, std::array<Eigen::Index, 1>{0});
    }
  } f;
  double x          = 0.;
  const auto result = minimize(block_objective(f), wrt(x));
  EXPECT_EQ(result.status, SolveResult::Status::Ptol);
  EXPECT_EQ(f.trials, 0);
  EXPECT_EQ(x, 0.);
}

TEST(BlockAccumulator, NormMatchesTrial)
{
  BlockAccumulator out(1);
  Eigen::VectorXd r = Eigen::VectorXd::Constant(1001, 1.6e-8);
  r[0]              = 1.;
  for (double value : r) { out.add_row(value, {}, {}); }
  EXPECT_EQ(out.norm(), r.stableNorm());
}

TEST(BlockAccumulator, EvaluateExpressionsOnce)
{
  int nr = 0, nj = 0;
  const auto r = Eigen::Vector2d::NullaryExpr([&]() { return double(++nr); });
  const auto J = Eigen::Vector2d::NullaryExpr([&]() { return double(++nj); });
  BlockAccumulator out(1);
  out.add(r, J);
  EXPECT_EQ(nr, 2);
  EXPECT_EQ(nj, 2);
  EXPECT_DOUBLE_EQ(out.norm(), std::sqrt(5.));
  EXPECT_EQ(out.gradient()[0], 5.);
  EXPECT_EQ(Eigen::MatrixXd(out.hessian())(0, 0), 5.);
}

TEST(BlockModel, UnalignedTrialDoesNotAcceptUphillStep)
{
  struct Objective
  {
    alignas(64) std::array<double, 1003> buffer{};
    Eigen::Map<Eigen::VectorXd> operator()(double x)
    {
      Eigen::Map<Eigen::VectorXd> r(buffer.data() + 1, 1002);
      r.setConstant(1.1e-8);
      r[0]    = 1.;
      r[1001] = 1e-7 + x + 1.5e7 * x * x;
      return r;
    }
    void linearize(BlockAccumulator & out, double x)
    {
      const auto r = (*this)(x);
      for (int i = 0; i < 1001; ++i) { out.add_row(r[i], {}, {}); }
      out.add_row(r[1001], std::array{1. + 3e7 * x}, std::array<Eigen::Index, 1>{0});
    }
  } f;
  double x = 0.;
  MinimizeOptions opts;
  opts.max_iter = 1;
  minimize(block_objective(f), wrt(x), opts);
  EXPECT_EQ(x, 0.);
}
