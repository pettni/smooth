// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#include <utility>

#include <Eigen/Sparse>
#include <gtest/gtest.h>

#include "smooth/optim.hpp"
#include "smooth/so3.hpp"

TEST(NLS, MultipleArgsStatic)
{
  smooth::SO3d g1, g2;
  g1.setRandom();
  g2.setRandom();

  auto f = [](auto v1, auto v2) {
    Eigen::Vector3d diff = (v1 - v2) - Eigen::Vector3d::Ones();
    Eigen::Matrix<double, 9, 1> ret;
    ret << v1.log(), v2.log(), diff;
    return ret;
  };

  smooth::MinimizeOptions opts;
  opts.ftol    = 1e-12;
  opts.ptol    = 1e-12;
  opts.verbose = true;

  smooth::minimize(f, smooth::wrt(g1, g2), opts);

  ASSERT_TRUE(g1.inverse().isApprox(g2, 1e-6));
}

TEST(NLS, MultipleArgsDynamic)
{
  smooth::SO3d g1, g2;
  g1.setRandom();
  g2.setRandom();

  auto f = [](auto v1, auto v2) -> Eigen::VectorXd {
    Eigen::VectorXd diff = (v1 - v2) - Eigen::Vector3d::Ones();
    Eigen::Matrix<double, 9, 1> ret;
    ret << v1.log(), v2.log(), diff;
    return ret;
  };

  smooth::MinimizeOptions opts;
  opts.ftol    = 1e-12;
  opts.ptol    = 1e-12;
  opts.verbose = true;

  smooth::minimize(f, smooth::wrt(g1, g2), opts);

  ASSERT_TRUE(g1.inverse().isApprox(g2, 1e-6));
}

TEST(NLS, MixedArgs)
{
  smooth::SO3d g0, g1;
  Eigen::VectorXd v(3);
  g0.setRandom();
  g1.setRandom();
  v.setRandom();

  auto f = [&](auto var_g, auto var_vec) -> Eigen::VectorXd {
    Eigen::Matrix<double, -1, 1> ret(6);
    ret << (var_g + var_vec.template head<3>()) - g0, var_vec - Eigen::Vector3d::Ones();
    return ret;
  };

  smooth::minimize(f, smooth::wrt(g1, v));

  auto g1_plus_v = g1 + v.head<3>();
  ASSERT_TRUE(g1_plus_v.isApprox(g0, 1e-6));
  ASSERT_TRUE(v.isApprox(Eigen::Vector3d::Ones(), 1e-6));
}

struct AnalyticSparseFunctor
{
  template<typename T>
  Eigen::VectorX<T> operator()(const smooth::SO3<T> & g1, const smooth::SO3<T> & g2, const smooth::SO3<T> & g3)
  {
    Eigen::VectorX<T> f(9);
    f.template segment<3>(0) = g1.log();
    f.template segment<3>(3) = (g3 - g2) - d23;
    f.template segment<3>(6) = (g1 - g3) - d31;
    return f;
  }

  auto value_and_jacobian(const smooth::SO3d & g1, const smooth::SO3d & g2, const smooth::SO3d & g3)
  {
    const Eigen::Matrix3d dr_f1_g1 = smooth::SO3d::dr_expinv(g1.log());

    const Eigen::Matrix3d dr_f2_g3 = smooth::SO3d::dr_expinv(g3 - g2);
    const Eigen::Matrix3d dr_f2_g2 = -smooth::SO3d::dl_expinv(g3 - g2);

    const Eigen::Matrix3d dr_f3_g1 = smooth::SO3d::dr_expinv(g1 - g3);
    const Eigen::Matrix3d dr_f3_g3 = -smooth::SO3d::dl_expinv(g1 - g3);

    Eigen::SparseMatrix<double> dr_f;
    dr_f.resize(9, 9);
    for (int i = 0; i != 3; ++i) {
      for (int j = 0; j != 3; ++j) {
        dr_f.insert(i, j) = dr_f1_g1(i, j);

        dr_f.insert(3 + i, 3 + j) = dr_f2_g2(i, j);
        dr_f.insert(3 + i, 6 + j) = dr_f2_g3(i, j);

        dr_f.insert(6 + i, 6 + j) = dr_f3_g3(i, j);
        dr_f.insert(6 + i, 0 + j) = dr_f3_g1(i, j);
      }
    }
    dr_f.makeCompressed();

    return std::make_tuple((*this)(g1, g2, g3), std::move(dr_f));
  }

  Eigen::Vector3d d23, d31;
};

TEST(NLS, AnalyticSparse)
{
  auto f = AnalyticSparseFunctor{Eigen::Vector3d::Random(), Eigen::Vector3d::Random()};

  smooth::SO3d g1a, g2a, g3a;
  g1a.setRandom();
  g2a.setRandom();
  g3a.setRandom();

  smooth::SO3d g1b = g1a, g2b = g2a, g3b = g3a;
  smooth::SO3d g1c = g1a, g2c = g2a, g3c = g3a;

  using Result = decltype(smooth::diff::dr<1>(f, smooth::wrt(g1a, g2a, g3a)));
  static_assert(std::is_same_v<std::tuple_element_t<1, Result>, Eigen::SparseMatrix<double>>);

  // solve with analytic diff
  smooth::minimize<smooth::diff::Type::Analytic>(f, smooth::wrt(g1a, g2a, g3a));

  // solve with numerical autodiff
  smooth::minimize<smooth::diff::Type::Numerical>(f, smooth::wrt(g1b, g2b, g3b));

  // solve with default autodiff
  smooth::minimize<smooth::diff::Type::Default>(f, smooth::wrt(g1c, g2c, g3c));

  ASSERT_TRUE(g1a.isApprox(g1b, 1e-5));
  ASSERT_TRUE(g2a.isApprox(g2b, 1e-5));
  ASSERT_TRUE(g3a.isApprox(g3b, 1e-5));

  ASSERT_TRUE(g1a.isApprox(g1c, 1e-5));
  ASSERT_TRUE(g2a.isApprox(g2c, 1e-5));
  ASSERT_TRUE(g3a.isApprox(g3c, 1e-5));
}

TEST(NLS, ReuseConstOptions)
{
  struct Objective
  {
    Eigen::Vector2d operator()(double x) const { return {x * x - 2., 0.}; }
    void linearize(smooth::BlockAccumulator & out, double x) const { out.add((*this)(x), Eigen::Vector2d(2. * x, 0.)); }
  } f;

  auto check = [](auto objective, const char * solver) {
    SCOPED_TRACE(solver);
    const smooth::MinimizeOptions opts;
    const auto copy = opts;
    auto solve      = [&](const smooth::MinimizeOptions & options) {
      double x          = .01;
      const auto result = smooth::minimize(objective, smooth::wrt(x), options);
      EXPECT_NEAR(x, std::sqrt(2.), 1e-6);
      return result;
    };

    const auto first = solve(opts);
    ASSERT_NE(first.status, smooth::SolveResult::Status::MaxIters);
    for (const auto * options : {&opts, &copy, &opts, &copy}) {
      const auto result = solve(*options);
      EXPECT_EQ(result.iter, first.iter);
      EXPECT_EQ(result.status, first.status);
    }
  };
  check(f, "ordinary");
  check(smooth::block_objective(f), "block");
}

TEST(NLS, CustomStrategyRetainsStateOnlyWithinSolve)
{
  struct RejectFirst
  {
    explicit RejectFirst(double delta) : retry_delta(delta) {}
    double retry_delta;
    bool rejected = false;
    double get_delta() const { return rejected ? retry_delta : 1.; }
    bool step_and_update(double) { return std::exchange(rejected, true); }
  };

  const smooth::MinimizeOptionsFor<RejectFirst> opts{.strat = RejectFirst{0.5}, .max_iter = 2};
  auto f = [](double x) { return Eigen::Vector2d(x, 0.); };
  for (int i = 0; i < 2; ++i) {
    double x = 3.;
    smooth::minimize(f, smooth::wrt(x), opts);
    // Only the second trial is accepted, with damping 1 / delta = 2.
    EXPECT_NEAR(x, 2., 1e-6);
    EXPECT_FALSE(opts.strat.rejected);
  }
}

TEST(NLS, StationaryResiduals)
{
  struct NoSteps : smooth::CeresStrategy
  {
    bool step_and_update(double)
    {
      ADD_FAILURE() << "Stationary residuals should not update the trust region";
      return false;
    }
  };
  const smooth::MinimizeOptionsFor<NoSteps> opts;
  double x           = 0;
  unsigned callbacks = 0;
  auto cb            = [&](double) { ++callbacks; };

  for (double offset : {0., 1.}) {
    auto f            = [offset](double) { return Eigen::Vector2d(offset, 0.); };
    const auto result = smooth::minimize<smooth::diff::Type::Numerical>(f, smooth::wrt(x), cb, opts);
    EXPECT_EQ(result.status, offset == 0 ? smooth::SolveResult::Status::Ftol : smooth::SolveResult::Status::Ptol);
  }
  EXPECT_EQ(callbacks, 2u);
}

TEST(NLS, RoundedPredictionDoesNotCommitTrial)
{
  // The constant residual dominates the norm, so the predicted reduction rounds to zero.
  auto f = [](double x) { return Eigen::Vector2d(1e20, x); };
  double x = 1;
  smooth::MinimizeOptions opts;
  opts.max_iter = 1;
  const auto result = smooth::minimize<smooth::diff::Type::Numerical>(f, smooth::wrt(x), opts);
  EXPECT_EQ(result.status, smooth::SolveResult::Status::MaxIters);
  EXPECT_EQ(x, 1.);
}

TEST(NLS, RetryAtSamePoint)
{
  struct Objective
  {
    int evaluations = 0, jacobians = 0;
    Eigen::Vector2d operator()(const Eigen::Vector2d & x)
    {
      ++evaluations;
      return x.array().square() - 2.;
    }
    std::tuple<Eigen::Vector2d, Eigen::Matrix2d> value_and_jacobian(const Eigen::Vector2d & x)
    {
      ++jacobians;
      return {(*this)(x), Eigen::Matrix2d((2. * x).asDiagonal())};
    }
  } f;

  // The initial Gauss-Newton step overshoots, forcing retries at the same point.
  Eigen::Vector2d x = Eigen::Vector2d::Constant(0.01);
  unsigned callbacks = 0;
  const auto result = smooth::minimize<smooth::diff::Type::Analytic>(
    f, smooth::wrt(x), [&](const auto &) { ++callbacks; }, smooth::MinimizeOptions{.verbose = true});

  EXPECT_NE(result.status, smooth::SolveResult::Status::MaxIters);
  EXPECT_TRUE(x.isApprox(Eigen::Vector2d::Constant(std::sqrt(2.)), 1e-6));
  ASSERT_GT(result.iter, callbacks - 1);
  EXPECT_EQ(f.jacobians, static_cast<int>(callbacks - 1));
  EXPECT_EQ(f.evaluations, f.jacobians + static_cast<int>(result.iter));
}

TEST(NLS, BorrowedJacobianAndInPlaceResidual)
{
  struct Residual : Eigen::Vector2d
  {
    explicit Residual(double x) : Eigen::Vector2d(x * x - 2., 0.) {}
    Residual(const Residual &) = delete;
  };
  struct Objective
  {
    Eigen::SparseMatrix<double> J{2, 1};
    int trials = 0, updates = 0;
    Residual operator()(double x)
    {
      ++trials;
      return Residual(x);
    }
    std::tuple<Residual, const Eigen::SparseMatrix<double> &> value_and_jacobian(double x)
    {
      ++updates;
      J.coeffRef(0, 0) = 2. * x;
      return std::tuple<Residual, const Eigen::SparseMatrix<double> &>(x, J);
    }
  } f;

  double x = .01;
  int callbacks = 0;
  smooth::minimize<smooth::diff::Type::Analytic>(f, smooth::wrt(x), [&](double) { ++callbacks; });
  EXPECT_NEAR(x, std::sqrt(2.), 1e-6);
  EXPECT_GT(f.trials, f.updates);
  EXPECT_EQ(f.updates, callbacks - 1);
}
