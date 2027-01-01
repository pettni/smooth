// Copyright (C) 2027 Petter Nilsson. MIT License.

#include <memory>

#include <gtest/gtest.h>

#include "smooth/optim.hpp"
#include "smooth/so3.hpp"

using namespace smooth;

TEST(ResidualBlocks, NumericalLocalTuples)
{
  int priors = 0, pairs = 0;
  auto prior = [&](const SO3d & g) {
    ++priors;
    return g.log();
  };
  auto relative = [&](const SO3d & a, const SO3d & b) -> Eigen::Vector3d {
    ++pairs;
    return (a - b) - Eigen::Vector3d::Ones();
  };
  const auto problem = residual_blocks(on<0>(prior), on<1>(prior), on<0, 1>(relative));
  SO3d a = SO3d::Identity(), b = SO3d::Identity();
  MinimizeOptions opts;
  opts.max_iter = 1;
  minimize<diff::Type::Numerical>(problem, wrt(a, b), opts);
  // Base point, one call per local tangent coordinate, and one trial.
  EXPECT_EQ(priors, 2 * (1 + 3 + 1));
  EXPECT_EQ(pairs, 1 + 6 + 1);
  EXPECT_TRUE(a.log().isApprox(Eigen::Vector3d::Constant(1. / 3.), 1e-4));
  EXPECT_TRUE(b.log().isApprox(-a.log(), 1e-6));
}

TEST(ResidualBlocks, DynamicOffsetsAndRepeatedArguments)
{
  auto problem = residual_blocks(
    on<0>([](const Eigen::VectorXd & v) -> Eigen::VectorXd { return v.array() - 1.; }),
    on<2, 0, 2>([](double x, const Eigen::VectorXd & v, double y) { return x + v.sum() + 2. * y - 9.; }));
  SO3d unused = SO3d::Identity();
  for (int n : {3, 6}) {
    Eigen::VectorXd v = Eigen::VectorXd::Zero(n);
    double x          = 0.;
    minimize(problem, wrt(v, unused, x));
    EXPECT_TRUE(v.isOnes(1e-6));
    EXPECT_NEAR(x, (9. - n) / 3., 1e-6);
    EXPECT_TRUE(unused.isApprox(SO3d::Identity()));
  }
}

TEST(ResidualBlocks, AnalyticRetriesUseOnlyCandidateValues)
{
  struct Square
  {
    int & updates;
    int & trials;
    double & accepted;
    double operator()(double x)
    {
      ++trials;
      EXPECT_NE(x, accepted);
      return x * x - 2.;
    }
    auto value_and_jacobian(double x)
    {
      ++updates;
      EXPECT_EQ(x, accepted);
      return std::pair{x * x - 2., Eigen::Vector<double, 1>(2. * x)};
    }
  };
  double x    = .01;
  int updates = 0, trials = 0, callbacks = 0;
  const auto result = minimize<diff::Type::Analytic>(
    residual_blocks(on<0>(Square{updates, trials, x})), wrt(x), [&](double) { ++callbacks; });
  EXPECT_NEAR(x, std::sqrt(2.), 1e-6);
  EXPECT_GT(trials, updates);
  EXPECT_EQ(trials, static_cast<int>(result.iter));
  EXPECT_EQ(updates, callbacks - 1);
}

TEST(ResidualBlocks, OwnsFunctorsAndSelectsDefaultPerBlock)
{
  struct Prior
  {
    double target;
    int & updates;
    double operator()(double x) const { return x - target; }
    auto value_and_jacobian(double x) const
    {
      ++updates;
      return std::pair{x - target, Eigen::Vector<double, 1>(1.)};
    }
  };
  int updates = 0;
  Prior prior{1., updates};
  auto problem = residual_blocks(
    on<0>(prior), on<0, 1>([d = std::make_unique<double>(2.)](double a, double b) { return b - a - *d; }));
  prior.target = 5.;
  double a = 0., b = 0.;
  MinimizeOptions opts;
  minimize(problem, wrt(a, b), opts);
  EXPECT_GT(updates, 0);
  EXPECT_NEAR(a, 1., 1e-6);
  EXPECT_NEAR(b, 3., 1e-6);

  updates = 0;
  a = b = 0.;
  minimize<diff::Type::Numerical>(problem, wrt(a, b));
  EXPECT_EQ(updates, 0);
  EXPECT_NEAR(b, 3., 1e-6);
}

TEST(ResidualBlocks, BorrowedResidualsAreConsumedInOrder)
{
  struct Measurement
  {
    Eigen::Vector<double, 1> & scratch;
    double target;
    const auto & operator()(double x) const
    {
      scratch[0] = x - target;
      return scratch;
    }
    auto value_and_jacobian(double x) const
    { return std::make_tuple(std::cref((*this)(x)), Eigen::Vector<double, 1>(1.)); }
  };
  Eigen::Vector<double, 1> scratch;
  const auto first = on<0>(Measurement{scratch, 1.});
  auto problem     = residual_blocks(first, first, on<0>(Measurement{scratch, 4.}));
  double x         = 1.5;
  minimize(problem, wrt(x));
  EXPECT_NEAR(x, 2., 1e-6);
}

TEST(ResidualBlocks, TrialRowCountCanChange)
{
  auto problem = residual_blocks(on<0>([](double x) -> Eigen::VectorXd {
    return Eigen::VectorXd::Constant(x < 0.5 ? 1 : x > 1.5 ? 3 : 2, x - 1.);
  }));
  for (double x : {0., 2.}) {
    minimize(problem, wrt(x));
    EXPECT_NEAR(x, 1., 1e-6);
  }
}
