// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#include <stdexcept>

#include <gtest/gtest.h>

#ifdef ENABLE_AUTODIFF_TESTS
#include "smooth/compat/autodiff.hpp"
#endif

#ifdef ENABLE_CERESDIFF_TESTS
#include "smooth/compat/ceres.hpp"
#endif

#include "smooth/diff.hpp"
#include "smooth/so3.hpp"

using namespace smooth;

template<diff::Type dm, typename TypeParam>
void run_rminus_test()
{
  TypeParam g1, g2;
  g1.setRandom();
  g2.setRandom();

  auto [f1, jac1] =
    diff::dr<1, dm>([&g2](auto v1) { return v1 - g2.template cast<typename decltype(v1)::Scalar>(); }, wrt(g1));
  auto [f2, jac2] =
    diff::dr<1, dm>([&g1](auto v2) { return g1.template cast<typename decltype(v2)::Scalar>() - v2; }, wrt(g2));
  auto [f3, jac3] = diff::dr<1, dm>([](auto v1, auto v2) { return v1 - v2; }, wrt(g1, g2));

  static_assert(decltype(jac1)::RowsAtCompileTime == traits::man<TypeParam>::Dof, "Error");
  static_assert(decltype(jac1)::ColsAtCompileTime == traits::man<TypeParam>::Dof, "Error");
  static_assert(decltype(jac2)::RowsAtCompileTime == traits::man<TypeParam>::Dof, "Error");
  static_assert(decltype(jac2)::ColsAtCompileTime == traits::man<TypeParam>::Dof, "Error");
  static_assert(decltype(jac3)::RowsAtCompileTime == traits::man<TypeParam>::Dof, "Error");
  static_assert(decltype(jac3)::ColsAtCompileTime == 2 * traits::man<TypeParam>::Dof, "Error");

  auto v         = g1 - g2;
  auto jac1_true = TypeParam::dr_expinv(v);
  auto jac2_true = (-TypeParam::dl_expinv(v)).eval();

  ASSERT_TRUE(f1.isApprox(f2));
  ASSERT_TRUE(f1.isApprox(v));

  ASSERT_TRUE(jac1.isApprox(jac1_true, 1e-5));
  ASSERT_TRUE(jac2.isApprox(jac2_true, 1e-5));
  ASSERT_TRUE(jac1.isApprox(jac3.template leftCols<traits::man<TypeParam>::Dof>(), 1e-5));
  ASSERT_TRUE(jac2.isApprox(jac3.template rightCols<traits::man<TypeParam>::Dof>(), 1e-5));
}

template<diff::Type dm, typename TypeParam>
void run_composition_test()
{
  TypeParam g1, g2;
  g1.setRandom();
  g2.setRandom();

  auto [f1, jac1] = diff::dr<1, dm>([](auto v1, auto v2) { return v1 * v2; }, wrt(g1, g2));

  static_assert(decltype(jac1)::RowsAtCompileTime == traits::man<TypeParam>::Dof, "Error");
  static_assert(decltype(jac1)::ColsAtCompileTime == 2 * traits::man<TypeParam>::Dof, "Error");

  ASSERT_EQ(jac1.rows(), traits::man<TypeParam>::Dof);
  ASSERT_EQ(jac1.cols(), 2 * traits::man<TypeParam>::Dof);

  auto jac1_true = g2.inverse().Ad();
  auto jac2_true = decltype(jac1_true)::Identity();

  ASSERT_TRUE(f1.isApprox(g1 * g2, 1e-5));

  ASSERT_TRUE(jac1.template leftCols<traits::man<TypeParam>::Dof>().isApprox(jac1_true, 1e-5));
  ASSERT_TRUE(jac1.template rightCols<traits::man<TypeParam>::Dof>().isApprox(jac2_true, 1e-5));
}

template<diff::Type dm, typename TypeParam>
void run_exp_test()
{
  typename TypeParam::Tangent a;
  a.setRandom();

  auto [f, jac] = diff::dr<1, dm>(
    [](auto var) { return TypeParam::template CastT<typename decltype(var)::Scalar>::exp(var); }, wrt(a));

  static_assert(decltype(jac)::RowsAtCompileTime == TypeParam::Dof, "Error");
  static_assert(decltype(jac)::ColsAtCompileTime == TypeParam::Dof, "Error");

  auto jac_true = TypeParam::dr_exp(a);

  ASSERT_TRUE(f.isApprox(TypeParam::exp(a), 1e-5));
  ASSERT_TRUE(jac.isApprox(jac_true, 1e-5));
}

template<int Nx, int Ny, diff::Type DiffType>
void test_linear(double prec = 1e-10)
{
  for (auto it = 0u; it != 10; ++it) {
    Eigen::Matrix<double, Nx, 1> t = Eigen::Matrix<double, Nx, 1>::Random();

    Eigen::Matrix<double, Ny, Nx> H = Eigen::Matrix<double, Ny, Nx>::Random();
    Eigen::Matrix<double, Ny, 1> h  = Eigen::Matrix<double, Ny, 1>::Random();

    auto f = [&H, &h]<typename T>(const Eigen::Matrix<T, Nx, 1> & var) -> Eigen::Matrix<T, Ny, 1> {
      return H * var + h;
    };

    const auto [fval, dr_f] = diff::dr<1, DiffType>(f, wrt(t));
    ASSERT_TRUE(fval.isApprox(f(t)));
    ASSERT_TRUE(dr_f.isApprox(H, prec));
  }
}

template<diff::Type DiffType>
void test_second()
{
  const auto f = []<typename T>(const Eigen::Vector3<T> & xx) -> T { return xx.squaredNorm(); };

  Eigen::Vector3d g{2, 4, 6};

  const auto [F, df, d2f] = diff::dr<2, DiffType>(f, wrt(g));

  ASSERT_NEAR(F, 2 * 2 + 4 * 4 + 6 * 6, 1e-6);
  ASSERT_TRUE(df.isApprox(Eigen::RowVector3d{4, 8, 12}, 1e-4));
  ASSERT_TRUE(d2f.isApprox(Eigen::Matrix3d{{2, 0, 0}, {0, 2, 0}, {0, 0, 2}}, 1e-4));
}

template<diff::Type DiffType>
void test_second_at_zero()
{
  const auto g = []<typename T>(T, Eigen::Vector2<T> x, Eigen::Vector<T, 1> u) -> T {
    return x.squaredNorm() + u.squaredNorm();
  };

  const double t                   = 0;
  const Eigen::Vector2d x          = Eigen::Vector2d::Zero();
  const Eigen::Vector<double, 1> u = Eigen::Vector<double, 1>::Zero();

  const auto [F, df, d2f] = diff::dr<2, DiffType>(g, wrt(t, x, u));

  ASSERT_LE((df - Eigen::RowVector4d::Zero()).cwiseAbs().maxCoeff(), 1e-3);

  ASSERT_TRUE(d2f.isApprox(Eigen::Matrix4d{
    {0, 0, 0, 0},
    {0, 2, 0, 0},
    {0, 0, 2, 0},
    {0, 0, 0, 2},
  }));
}

template<diff::Type DiffType>
void test_second_multi()
{
  const auto f = []<typename T>(const Eigen::Vector3<T> & xx, const Eigen::Vector3<T> & yy) -> T {
    return xx.squaredNorm() + yy.norm() + xx.dot(yy);
  };

  Eigen::Vector3d x{2, 4, 6};
  Eigen::Vector3d y{2, 4, 6};

  const auto ny = y.norm();

  const auto [F, df, d2f] = diff::dr<2, DiffType>(f, wrt(x, y));

  const Eigen::RowVector3d df_dx_expected = 2 * x + y;
  const Eigen::RowVector3d df_dy_expected = y / ny + x;

  const Eigen::Matrix3d d2f_dx2_expected = 2 * Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d d2f_dy2_expected = Eigen::Matrix3d::Identity() / ny - y * y.transpose() / (ny * ny * ny);
  const Eigen::Matrix3d d2f_dxy_expected = Eigen::Matrix3d::Identity();

  ASSERT_TRUE(df.head(3).isApprox(df_dx_expected, 1e-4));
  ASSERT_TRUE(df.tail(3).isApprox(df_dy_expected, 1e-4));

  ASSERT_TRUE(d2f.block(0, 0, 3, 3).isApprox(d2f_dx2_expected, 1e-4));
  ASSERT_TRUE(d2f.block(3, 3, 3, 3).isApprox(d2f_dy2_expected, 1e-4));

  ASSERT_TRUE(d2f.block(0, 3, 3, 3).isApprox(d2f_dxy_expected));
  ASSERT_TRUE(d2f.block(3, 0, 3, 3).isApprox(d2f_dxy_expected));
}

template<diff::Type DiffType>
void test_partial()
{
  auto f = []<typename T>(const T & v1, const Eigen::Vector2<T> & v2, const smooth::SO3<T> & v3) -> T {
    return v1 * v2.sum() + v3.log().sum();
  };

  std::srand(5);

  const double x1          = Eigen::Vector2d::Random().x();
  const Eigen::Vector2d x2 = Eigen::Vector2d::Random();
  smooth::SO3d x3          = smooth::SO3d::Random();

  // all derivatives
  const auto [fval, df_dx] = diff::dr<1, DiffType>(f, smooth::wrt(x1, x2, x3));
  ASSERT_EQ(df_dx.cols(), 6);

  {
    const auto [fval_part, df_dx_part] = diff::dr<1, DiffType>(f, smooth::wrt(x1, x2, x3), std::index_sequence<0>{});

    ASSERT_DOUBLE_EQ(fval, fval_part);
    ASSERT_TRUE(df_dx_part.isApprox(df_dx.leftCols(1), 1e-5));
  }

  {
    const auto [fval_part, df_dx_part] = diff::dr<1, DiffType>(f, smooth::wrt(x1, x2, x3), std::index_sequence<1>{});

    ASSERT_DOUBLE_EQ(fval, fval_part);
    ASSERT_EQ(df_dx_part.cols(), 2);
    ASSERT_TRUE(df_dx_part.isApprox(df_dx.middleCols(1, 2), 1e-5));
  }

  {
    const auto [fval_part, df_dx_part] = diff::dr<1, DiffType>(f, smooth::wrt(x1, x2, x3), std::index_sequence<0, 2>{});

    ASSERT_DOUBLE_EQ(fval, fval_part);
    ASSERT_EQ(df_dx_part.cols(), 4);
    ASSERT_TRUE(df_dx_part.leftCols(1).isApprox(df_dx.leftCols(1), 1e-5));
    ASSERT_TRUE(df_dx_part.rightCols(3).isApprox(df_dx.rightCols(3), 1e-5));
  }
}

TEST(Differentiation, NumericalSuite)
{
  test_linear<3, 3, diff::Type::Numerical>(1e-6);
  test_linear<3, 10, diff::Type::Numerical>(1e-6);
  test_linear<10, 3, diff::Type::Numerical>(1e-6);

  run_rminus_test<diff::Type::Numerical, SO3d>();
  run_composition_test<diff::Type::Numerical, SO3d>();
  run_exp_test<diff::Type::Numerical, SO3d>();

  test_second<diff::Type::Numerical>();
  test_second_multi<diff::Type::Numerical>();
  test_second_at_zero<diff::Type::Numerical>();

  test_partial<diff::Type::Numerical>();
}

#ifdef ENABLE_AUTODIFF_TESTS
TEST(Differentiation, AutodiffSuite)
{
  test_linear<3, 3, diff::Type::Autodiff>();
  test_linear<3, 10, diff::Type::Autodiff>();
  test_linear<10, 3, diff::Type::Autodiff>();

  run_rminus_test<diff::Type::Autodiff, SO3d>();
  run_composition_test<diff::Type::Autodiff, SO3d>();
  run_exp_test<diff::Type::Autodiff, SO3d>();

  test_second<diff::Type::Autodiff>();
  test_second_multi<diff::Type::Autodiff>();
  test_second_at_zero<diff::Type::Autodiff>();

  test_partial<diff::Type::Autodiff>();
}
#endif

#ifdef ENABLE_CERESDIFF_TESTS
TEST(Differentiation, CeresSuite)
{
  test_linear<3, 3, diff::Type::Ceres>();
  test_linear<3, 10, diff::Type::Ceres>();
  test_linear<10, 3, diff::Type::Ceres>();

  run_rminus_test<diff::Type::Ceres, SO3d>();
  run_composition_test<diff::Type::Ceres, SO3d>();
  run_exp_test<diff::Type::Ceres, SO3d>();

  test_partial<diff::Type::Ceres>();
}
#endif

TEST(Differentiation, Const)
{
  const auto f    = [](const auto & xx) { return xx.log(); };
  SO3d g          = SO3d::Random();
  const SO3d g_nc = g;

  const auto [v1, d1] = diff::detail::dr_numerical(f, wrt(g));
  const auto [v2, d2] = diff::detail::dr_numerical(f, wrt(g_nc));

  ASSERT_TRUE(v1.isApprox(v2));
  ASSERT_TRUE(d1.isApprox(d2));
}

TEST(Differentiation, Dynamic)
{
  Eigen::VectorXd v(3);
  v.setRandom();

  auto [f1, jac1] = diff::dr<1, diff::Type::Numerical>([](auto v1) { return (2 * v1).eval(); }, wrt(v));

  static_assert(decltype(jac1)::RowsAtCompileTime == -1, "Error");
  static_assert(decltype(jac1)::ColsAtCompileTime == -1, "Error");

  ASSERT_EQ(f1.size(), 3);
  ASSERT_EQ(jac1.cols(), 3);
  ASSERT_EQ(jac1.rows(), 3);

  Eigen::Matrix3d diag = Eigen::Vector3d::Constant(2).asDiagonal();
  ASSERT_TRUE(jac1.isApprox(diag, 1e-5));
}

TEST(Differentiation, Mixed)
{
  Eigen::Vector3d v(3);
  v.setRandom();

  auto [f1, jac1] = diff::dr<1, diff::Type::Numerical>(
    [](auto v1) {
      Eigen::VectorXd ret(2);
      ret << 2. * v1(1), 2. * v1(0);
      return ret;
    },
    wrt(v));

  static_assert(decltype(jac1)::RowsAtCompileTime == -1, "Error");
  static_assert(decltype(jac1)::ColsAtCompileTime == 3, "Error");

  ASSERT_EQ(f1.size(), 2);
  ASSERT_EQ(jac1.cols(), 3);
  ASSERT_EQ(jac1.rows(), 2);

  Eigen::Matrix<double, 2, 3> diag;
  diag.setZero();
  diag(0, 1) = 2;
  diag(1, 0) = 2;
  ASSERT_TRUE(jac1.isApprox(diag, 1e-5));
}

TEST(Differentiation, RestoreAfterException)
{
  Eigen::VectorXd x = Eigen::VectorXd::Ones(3);
  auto fail = [](const Eigen::VectorXd & v) {
    if (v(0) != 1.) { throw std::runtime_error("perturbed"); }
    return v.sum();
  };
  EXPECT_THROW((diff::dr<1, diff::Type::Numerical>(fail, wrt(x))), std::runtime_error);
  EXPECT_EQ(x, Eigen::VectorXd::Ones(3));

  double a = 1.;
  auto nested = [](double v) {
    if (v > 1.0002) { throw std::runtime_error("double perturbation"); }
    return v;
  };
  EXPECT_THROW((diff::dr<2, diff::Type::Numerical>(nested, wrt(a))), std::runtime_error);
  EXPECT_EQ(a, 1.);
}

TEST(Differentiation, ReuseSinglePerturbations)
{
  Eigen::VectorXd x(2);
  x << 2., -3.;
  double y = 4.;
  int calls = 0;
  auto f = [&](const Eigen::VectorXd & v, double a) {
    ++calls;
    return v.squaredNorm() + a * v(1);
  };
  const auto [value, jac, hess] = diff::dr<2, diff::Type::Numerical>(f, wrt(x, y));
  EXPECT_EQ(calls, 1 + 3 + 3 * 3);
  EXPECT_EQ(value, 1.);
  EXPECT_TRUE(jac.isApprox(Eigen::RowVector3d(4., -2., -3.), 1e-3));
  Eigen::Matrix3d expected;
  expected << 2., 0., 0., 0., 2., 1., 0., 1., 0.;
  EXPECT_TRUE(hess.isApprox(expected, 1e-6));
}

TEST(Differentiation, SmallCoordinatesWithOffset)
{
  Eigen::Vector2d x(1e-15, -1e-15);
  auto f = [](const Eigen::Vector2d & v) { return 1. + v.x() + v.x() * v.y(); };
  const auto [value, jac] = diff::dr<1, diff::Type::Numerical>(f, wrt(x));
  const auto [value2, jac2, hess] = diff::dr<2, diff::Type::Numerical>(f, wrt(x));
  EXPECT_EQ(value, value2);
  EXPECT_NEAR(jac(0), 1., 1e-7);
  EXPECT_NEAR(jac2(0), 1., 1e-7);
  EXPECT_NEAR(hess(0, 1), 1., 1e-6);
  EXPECT_NEAR(hess(1, 0), 1., 1e-6);
}

TEST(Differentiation, SmallCoordinateCurvature)
{
  Eigen::Vector2d x(1e-5, -1e-15);
  const auto original = x;
  auto f = [](const Eigen::Vector2d & v) {
    EXPECT_GT(v.x(), 0.);
    EXPECT_LT(v.y(), 0.);
    return v.squaredNorm();
  };
  const auto [value, jac] = diff::dr<1, diff::Type::Numerical>(f, wrt(x));
  EXPECT_NEAR(jac(0), 2. * x.x(), 1e-13);
  const auto [value2, jac2, hess] = diff::dr<2, diff::Type::Numerical>(f, wrt(x));
  EXPECT_EQ(value, value2);
  EXPECT_TRUE(hess.isApprox(2. * Eigen::Matrix2d::Identity(), 1e-10));
  EXPECT_EQ(x, original);
}
