// Copyright (C) 2023 Petter Nilsson. MIT License.

#include <gtest/gtest.h>

#include "smooth/diff.hpp"
#include "smooth/manifolds.hpp"
#include "smooth/manifolds/any.hpp"
#include "smooth/manifolds/submanifold.hpp"
#include "smooth/so3.hpp"

using namespace smooth;

template<class T>
concept HasAmbientJacobian = requires(const T & x) { x.dr_m(); };

static_assert(HasAmbientJacobian<SubManifold<SO3d>>);
static_assert(!HasAmbientJacobian<SubManifold<AnyManifold>>);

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
  Eigen::Matrix<double, 4, 2> P;
  P << 0., 0., 1., 0., 0., 0., 0., 1.;
  EXPECT_EQ(point.dr_m(), P);

  const Eigen::Vector2d step(5., -1.);
  const auto moved = smooth::rplus(point, step);
  EXPECT_EQ(moved.m(), Eigen::Vector4d(1., 7., 3., 3.));
  EXPECT_EQ(smooth::rminus(moved, point), step);

  const SubManifold<Eigen::Vector4d> fixed(x, Eigen::Vector4i(2, 0, 3, 1));
  ASSERT_EQ(fixed.dof(), 0);
  const Eigen::Vector<double, 0> empty;
  EXPECT_EQ(smooth::rplus(fixed, empty).m(), x);
  EXPECT_EQ(smooth::rminus(fixed, fixed).size(), 0);
  EXPECT_EQ(fixed.dr_m().rows(), x.size());
  EXPECT_EQ(fixed.dr_m().cols(), 0);
}

TEST(SubManifold, TypeErasedAmbientValue)
{
  const SO3d x = SO3d::Identity();
  const SubManifold<AnyManifold> point(AnyManifold(x), Eigen::VectorXi{{1}});
  const Eigen::VectorXd steps = Eigen::VectorXd::LinSpaced(6, 0., 0.5);
  const auto trial            = smooth::rplus(point, steps.tail(2));
  EXPECT_TRUE(trial.m().get<SO3d>().isApprox(smooth::rplus(x, Eigen::Vector3d(.4, 0., .5))));
  EXPECT_TRUE(smooth::rminus(trial, point).isApprox(steps.tail(2)));
  EXPECT_TRUE(point.m().get<SO3d>().isApprox(x));
}

TEST(SubManifold, TypeErasedSubManifold)
{
  const SubManifold<SO3d> rotation;
  EXPECT_TRUE(rotation.m().isApprox(SO3d::Identity()));
  EXPECT_EQ(rotation.dof(), 3);

  const AnyManifold erased(SubManifold<SO3d>(rotation.m(), Eigen::VectorXi{{1}}));
  const Eigen::Vector2d step(.4, .5);
  const auto trial = smooth::rplus(erased, step);
  EXPECT_EQ(trial.get<SubManifold<SO3d>>().coordinates(), step);
  EXPECT_TRUE(smooth::rminus(trial, erased).isApprox(step));
}

TEST(SubManifold, CastPreservesValueAndConstraints)
{
  const SubManifold<Eigen::Vector3d> point(Eigen::Vector3d(5., 2., 7.), Eigen::VectorXi{{1}});
  const auto converted = smooth::cast<float>(point);
  EXPECT_EQ(converted.m(), point.m().cast<float>());
  EXPECT_EQ(converted.fixed_dims(), point.fixed_dims());
}

TEST(SubManifold, FixedOriginAcrossSteps)
{
  const SO3d origin = SO3d::exp(Eigen::Vector3d(.2, .1, -.3));
  const SubManifold<SO3d> start(origin, Eigen::VectorXi{{2}});
  const Eigen::Vector2d x(.4, 0.), y(0., .5);
  const auto first = smooth::rplus(start, x);
  const auto xy    = smooth::rplus(first, y);
  const auto yx    = smooth::rplus(smooth::rplus(start, y), x);

  EXPECT_TRUE(xy.m0().isApprox(origin));
  EXPECT_TRUE(xy.m().isApprox(yx.m()));
  EXPECT_TRUE(xy.m().isApprox(smooth::rplus(origin, Eigen::Vector3d(.4, .5, 0.))));
  EXPECT_TRUE(xy.coordinates().isApprox(x + y));
  EXPECT_EQ(smooth::rminus(xy, first), y);
  EXPECT_TRUE(smooth::rplus(start, smooth::rminus(xy, start)).m().isApprox(xy.m()));
}

TEST(SubManifold, CoordinatesSurviveRotationWrapAndCast)
{
  const SubManifold<SO3d> start(SO3d::Identity(), Eigen::Vector2i(2, 0));
  const Eigen::Vector<double, 1> step(4.);
  const auto point      = smooth::rplus(start, step);
  const auto difference = smooth::rminus(point, start);
  ASSERT_EQ(difference.size(), 1);
  EXPECT_DOUBLE_EQ(difference[0], 4.);
  EXPECT_TRUE(smooth::rplus(point, -step).m().isApprox(start.m()));

  const auto converted = smooth::cast<float>(point);
  EXPECT_EQ(converted.fixed_dims(), Eigen::Vector2i(0, 2));
  EXPECT_TRUE(converted.coordinates().isApprox(step.cast<float>()));
  EXPECT_TRUE(converted.m().isApprox(point.m().cast<float>()));
}

TEST(SubManifold, DynamicAndFullyFixed)
{
  using Point = SubManifold<Eigen::VectorXd>;
  EXPECT_EQ(Point{}.dof(), 0);
  const auto free = smooth::Default<Point>(3);
  EXPECT_EQ(free.m(), Eigen::Vector3d::Zero());
  EXPECT_EQ(free.dr_m(), Eigen::Matrix3d::Identity());

  const Eigen::Vector3d value(1., 2., 3.);
  const Point fixed(value, Eigen::Vector4i(2, 1, 0, 1));
  ASSERT_EQ(fixed.dof(), 0);
  EXPECT_EQ(smooth::rplus(fixed, Eigen::VectorXd{}).m(), value);
  EXPECT_EQ(smooth::rminus(fixed, fixed).size(), 0);
  EXPECT_EQ(fixed.dr_m().rows(), value.size());
  EXPECT_EQ(fixed.dr_m().cols(), 0);
}

TEST(SubManifold, AmbientJacobianAtNonzeroCoordinates)
{
  const SO3d origin = SO3d::exp(Eigen::Vector3d(.2, .1, -.3));
  const Eigen::VectorXi fixed{{1}};
  const Eigen::Vector2d step(.4, .5);
  auto anchored      = smooth::rplus(SubManifold<SO3d>(origin, fixed), step);
  const auto ambient = [](const auto & point) { return point.m(); };
  const auto [a, Ja] = smooth::diff::dr<1, smooth::diff::Type::Numerical>(ambient, smooth::wrt(anchored));
  EXPECT_TRUE(a.isApprox(anchored.m()));
  EXPECT_TRUE(Ja.isApprox(anchored.dr_m(), 1e-6));
}

TEST(SubManifold, FullChartJacobianDependsOnCoordinates)
{
  const SubManifold<SO3d> start(SO3d::Identity());
  const Eigen::Vector3d u(.1, -.3, .4);
  EXPECT_TRUE(start.dr_m().isApprox(Eigen::Matrix3d::Identity()));
  EXPECT_TRUE(smooth::rplus(start, u).dr_m().isApprox(SO3d::dr_exp(u)));

  const SubManifold<SO3d> fixed(SO3d::Identity(), Eigen::Vector3i(0, 1, 2));
  EXPECT_EQ(fixed.dr_m().rows(), 3);
  EXPECT_EQ(fixed.dr_m().cols(), 0);
}
