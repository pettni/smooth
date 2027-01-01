// Copyright (C) 2023 Petter Nilsson. MIT License.

#include <gtest/gtest.h>

#include "smooth/manifolds.hpp"
#include "smooth/manifolds/any.hpp"
#include "smooth/manifolds/submanifold.hpp"
#include "smooth/so3.hpp"

using namespace smooth;

TEST(SubManifold, SO3plus)
{
  std::srand(42);
  smooth::SO3d x = smooth::SO3d::Random();

  smooth::SubManifold<smooth::SO3d> sm(x, Eigen::VectorXi{{1}});

  static_assert(smooth::Manifold<decltype(sm)>);

  ASSERT_EQ(x.dof(), 3);
  ASSERT_EQ(sm.dof(), 2);
  ASSERT_TRUE(sm.fixed_dims().isApprox(Eigen::VectorXi{{1}}));

  const Eigen::Vector2d a = Eigen::Vector2d::Random();
  Eigen::Vector3d alift;
  alift(0) = a(0);
  alift(1) = 0;
  alift(2) = a(1);

  const SubManifold<SO3<double>> sm_p = smooth::rplus(sm, a);
  const auto m_p                      = smooth::rplus(x, alift);

  ASSERT_TRUE(m_p.isApprox(sm_p.m()));

  const SubManifold<SO3d> free(x);
  EXPECT_TRUE(smooth::rplus(free, alift).m().isApprox(m_p));

  const auto diff = smooth::rminus(sm_p, sm);
  ASSERT_TRUE(diff.isApprox(a));
}

TEST(SubManifold, DynamicUpdates)
{
  const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(5, 1., 5.);
  const SubManifold<Eigen::VectorXd> free(x);
  const auto moved = smooth::rplus(free, x.reverse());
  EXPECT_TRUE(moved.m().isApprox(x + x.reverse()));
  EXPECT_TRUE(smooth::rminus(moved, free).isApprox(x.reverse()));

  const SubManifold<Eigen::VectorXd> constrained(x, Eigen::Vector2i(3, 0));
  const Eigen::Vector3d step(1., -1., 2.);
  const auto updated = smooth::rplus(constrained, step);
  EXPECT_TRUE(updated.fixed_dims().isApprox(Eigen::Vector2i(0, 3)));
  EXPECT_TRUE(updated.m().isApprox(Eigen::Vector<double, 5>(1., 3., 2., 4., 7.)));
  EXPECT_TRUE(smooth::rminus(updated, constrained).isApprox(step));
  EXPECT_TRUE(smooth::rplus(updated, -step).m().isApprox(x));
}

TEST(SubManifold, RepeatedFixedDimensions)
{
  const Eigen::Vector4d x(1., 2., 3., 4.);
  const SubManifold<Eigen::Vector4d> point(x, Eigen::Vector3i(2, 0, 0));
  ASSERT_EQ(point.dof(), 2);
  EXPECT_EQ(point.fixed_dims(), Eigen::Vector2i(0, 2));

  const Eigen::Vector2d step(5., -1.);
  const auto moved = smooth::rplus(point, step);
  EXPECT_EQ(moved.m(), Eigen::Vector4d(1., 7., 3., 3.));
  EXPECT_EQ(smooth::rminus(moved, point), step);

  const SubManifold<Eigen::Vector4d> fixed(x, Eigen::Vector4i(2, 0, 3, 1));
  ASSERT_EQ(fixed.dof(), 0);
  const Eigen::Vector<double, 0> empty;
  EXPECT_EQ(smooth::rplus(fixed, empty).m(), x);
  EXPECT_EQ(smooth::rminus(fixed, fixed).size(), 0);
}

TEST(SubManifold, TypeErasedTrial)
{
  const SO3d x = SO3d::Identity();
  const SubManifold<AnyManifold> point{AnyManifold(x)};
  const Eigen::VectorXd steps = Eigen::VectorXd::LinSpaced(6, 0., 0.5);
  const auto trial            = smooth::rplus(point, steps.tail(3));
  EXPECT_TRUE(trial.m().get<SO3d>().isApprox(smooth::rplus(x, steps.tail(3))));
  EXPECT_TRUE(smooth::rminus(trial, point).isApprox(steps.tail(3)));
  EXPECT_TRUE(point.m().get<SO3d>().isApprox(x));
}

TEST(SubManifold, DefaultValue)
{
  const SubManifold<SO3d> rotation;
  EXPECT_TRUE(rotation.m().isApprox(SO3d::Identity()));
  EXPECT_EQ(rotation.dof(), 3);

  using Point = SubManifold<Eigen::VectorXd>;
  EXPECT_EQ(Point{}.dof(), 0);
  const auto point = smooth::Default<Point>(4);
  EXPECT_EQ(point.dof(), 4);
  EXPECT_EQ(point.m(), Eigen::Vector4d::Zero());
}

TEST(SubManifold, CastPreservesValueAndConstraints)
{
  const SubManifold<Eigen::Vector3d> point(Eigen::Vector3d(5., 2., 7.), Eigen::VectorXi{{1}});
  const auto converted = smooth::cast<float>(point);
  EXPECT_EQ(converted.m(), point.m().cast<float>());
  EXPECT_EQ(converted.fixed_dims(), point.fixed_dims());
}

TEST(SubManifold, FixedCoordinatesApplyToEachStep)
{
  const SubManifold<SO3d> start(SO3d::Identity(), Eigen::VectorXi{{2}});
  const auto first = smooth::rplus(start, Eigen::Vector2d(0.4, 0.));
  const auto last  = smooth::rplus(first, Eigen::Vector2d(0., 0.5));

  EXPECT_TRUE(smooth::rminus(last, first).isApprox(Eigen::Vector2d(0., 0.5)));
  const Eigen::Vector3d net = smooth::rminus(last.m(), start.m());
  EXPECT_GT(std::abs(net.z()), 0.05);
  EXPECT_TRUE(smooth::rminus(last, start).isApprox(net.head<2>()));
}
