#include <array>
#include <ranges>

#include <gtest/gtest.h>

#include "smooth/se3.hpp"
#include "smooth/spline/cumulative_spline.hpp"

namespace {

using G = smooth::SE3d;
using T = smooth::Tangent<G>;
using J = smooth::SplineJacobian<G, 3>;

constexpr auto basis = smooth::polynomial_cumulative_basis<smooth::PolynomialBasis::Bspline, 3>();
const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> M(basis[0].data());

const std::array<G, 4> knots{
  G::exp(T{0.2, -0.1, 0.1, 0.1, -0.2, 0.3}),
  G::exp(T{0.3, 0.2, -0.4, 0.2, -0.1, 0.5}),
  G::exp(T{-0.1, 0.6, 0.2, -0.3, 0.5, 0.1}),
  G::exp(T{0.4, -0.1, 0.4, 0.1, -0.2, -0.2}),
};

TEST(CSplineCombined, OptionalOutputs)
{
  std::size_t reads = 0;
  auto view         = knots | std::views::transform([&](const G & g) -> const G & {
                ++reads;
                return g;
                      });
  for (double u : {0., 0.37, 1.}) {
    T v, a, j;
    J dv, da;
    const auto value = smooth::cspline_eval_gs<3>(knots, M, u, v, a, j);
    const auto jac   = smooth::cspline_eval_dg_dgs<3>(knots, M, u, dv, da);
    for (unsigned mask = 0; mask < 32; ++mask) {
      SCOPED_TRACE(mask);
      T vc, ac, jc;
      J dvc, dac;
      smooth::OptTangent<G> vel, acc, jer;
      smooth::OptSplineJacobian<G, 3> dvel, dacc;
      if (mask & 1u) { vel = vc; }
      if (mask & 2u) { acc = ac; }
      if (mask & 4u) { jer = jc; }
      if (mask & 8u) { dvel = dvc; }
      if (mask & 16u) { dacc = dac; }
      reads              = 0;
      const auto [x, dx] = smooth::cspline_eval_gs_with_jacobian<3>(view, M, u, vel, acc, jer, dvel, dacc);
      EXPECT_EQ(reads, knots.size());
      EXPECT_TRUE(x.isApprox(value));
      EXPECT_TRUE(dx.isApprox(jac));
      if (vel) { EXPECT_TRUE(vc.isApprox(v)); }
      if (acc) { EXPECT_TRUE(ac.isApprox(a)); }
      if (jer) { EXPECT_TRUE(jc.isApprox(j)); }
      if (dvel) { EXPECT_TRUE(dvc.isApprox(dv)); }
      if (dacc) { EXPECT_TRUE(dac.isApprox(da)); }
    }
  }
}

TEST(CSplineCombined, CentralDifferences)
{
  constexpr double u = 0.43, h = 1e-6;
  T v, a, j, vp, vm, ap, am;
  J dv, da;
  const auto [x, dx] = smooth::cspline_eval_gs_with_jacobian<3>(knots, M, u, v, a, j, dv, da);
  const auto xp      = smooth::cspline_eval_gs<3>(knots, M, u + h, vp, ap);
  const auto xm      = smooth::cspline_eval_gs<3>(knots, M, u - h, vm, am);
  EXPECT_LT((v - ((xp - x) - (xm - x)) / (2 * h)).norm(), 1e-8);
  EXPECT_LT((a - (vp - vm) / (2 * h)).norm(), 1e-8);
  EXPECT_LT((j - (ap - am) / (2 * h)).norm(), 1e-8);

  for (Eigen::Index col = 0; col < dx.cols(); ++col) {
    SCOPED_TRACE(col);
    auto plus = knots, minus = knots;
    const auto i  = static_cast<std::size_t>(col / 6);
    plus[i]       = knots[i] + h * T::Unit(col % 6);
    minus[i]      = knots[i] + (-h) * T::Unit(col % 6);
    const auto gp = smooth::cspline_eval_gs<3>(plus, M, u, vp, ap);
    const auto gm = smooth::cspline_eval_gs<3>(minus, M, u, vm, am);
    EXPECT_LT((dx.col(col) - ((gp - x) - (gm - x)) / (2 * h)).norm(), 1e-8);
    EXPECT_LT((dv.col(col) - (vp - vm) / (2 * h)).norm(), 1e-8);
    EXPECT_LT((da.col(col) - (ap - am) / (2 * h)).norm(), 1e-8);
  }
}

TEST(CSplineCombined, LinearEuclidean)
{
  using V = Eigen::Vector2d;
  const std::array<V, 2> points{V{1., -2.}, V{3., 1.}};
  V v, a, j;
  smooth::SplineJacobian<V, 1> dv, da;
  const auto [x, dx] =
    smooth::cspline_eval_gs_with_jacobian<1>(points, Eigen::Matrix2d::Identity(), 0.25, v, a, j, dv, da);
  EXPECT_TRUE(x.isApprox(V(1.5, -1.25)));
  EXPECT_TRUE(v.isApprox(points[1] - points[0]));
  EXPECT_TRUE(a.isZero());
  EXPECT_TRUE(j.isZero());
  EXPECT_TRUE(dx.leftCols(2).isApprox(0.75 * Eigen::Matrix2d::Identity()));
  EXPECT_TRUE(dx.rightCols(2).isApprox(0.25 * Eigen::Matrix2d::Identity()));
  EXPECT_TRUE(dv.leftCols(2).isApprox(-Eigen::Matrix2d::Identity()));
  EXPECT_TRUE(dv.rightCols(2).isIdentity());
  EXPECT_TRUE(da.isZero());
}

}  // namespace
