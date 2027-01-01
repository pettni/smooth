// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#include <gtest/gtest.h>

#include "smooth/diff.hpp"

struct Functor
{
  Eigen::Matrix<double, 5, 5> hess{};

  double operator()(const Eigen::Vector2d &) const { return 0.; }

  std::tuple<double, Eigen::RowVector<double, 5>> value_and_jacobian(const Eigen::Vector2d &) const
  {
    return {0., Eigen::RowVector<double, 5>::Zero()};
  }

  std::reference_wrapper<const Eigen::Matrix<double, 5, 5>> hessian(const Eigen::Vector2d &)
  {
    hess.setConstant(1);
    return hess;
  }
};

TEST(DiffAnalytic, ReturnType)
{
  Functor f{};

  Eigen::Vector2d x = Eigen::Vector2d::Random();

  auto [fv1, dfv1] = smooth::diff::dr<1, smooth::diff::Type::Analytic>(f, smooth::wrt(x));
  static_assert(std::is_same_v<decltype(fv1), double>);
  static_assert(std::is_same_v<decltype(dfv1), Eigen::RowVector<double, 5>>);

  auto [fv2, dfv2, d2fv2] = smooth::diff::dr<2>(f, smooth::wrt(x));
  static_assert(std::is_same_v<decltype(fv2), double>);
  static_assert(std::is_same_v<decltype(dfv2), Eigen::RowVector<double, 5>>);
  static_assert(std::is_same_v<decltype(d2fv2), const Eigen::Matrix<double, 5, 5> &>);
}

TEST(DiffAnalytic, JointEvaluation)
{
  struct Product
  {
    int values = 0, joint = 0;

    double operator()(double x, double y)
    {
      ++values;
      return x * y;
    }

    auto value_and_jacobian(double x, double y)
    {
      ++joint;
      return std::make_tuple(x * y, Eigen::RowVector2d(y, x));
    }
  } f;

  double x = 2., y = 3.;
  const auto args = smooth::wrt(x, y);
  const auto [value, J] = smooth::diff::dr<1>(f, args);
  EXPECT_EQ(value, 6.);
  EXPECT_EQ(J, Eigen::RowVector2d(3., 2.));
  EXPECT_EQ(f.joint, 1);
  EXPECT_EQ(f.values, 0);

  const auto [trial] = smooth::diff::dr<0>(f, args);
  EXPECT_EQ(trial, value);
  EXPECT_EQ(f.joint, 1);
  EXPECT_EQ(f.values, 1);
}

TEST(DiffAnalytic, FirstOrderOnly)
{
  struct Square
  {
    auto value_and_jacobian(double x) const { return std::make_pair(x * x, Eigen::Vector<double, 1>(2 * x)); }
  };

  double x = 3.;
  const auto [value, J] = smooth::diff::dr<1, smooth::diff::Type::Analytic>(Square{}, smooth::wrt(x));
  EXPECT_EQ(value, 9.);
  EXPECT_EQ(J(0), 6.);
}
