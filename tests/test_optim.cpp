// Copyright (C) 2022 Petter Nilsson. MIT License.

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <gtest/gtest.h>
#include <smooth/diff.hpp>
#include <smooth/optim/tr_solver.hpp>

using namespace smooth;

TEST(TrustRegion, dphi)
{
  static constexpr int N = 5;
  static constexpr int M = 10;

  for (auto iter = 0u; iter < 5; ++iter) {
    const Eigen::MatrixXd Jd = Eigen::MatrixXd::Random(M, N);
    const Eigen::VectorXd d  = Eigen::VectorXd::Random(N).cwiseAbs();
    const Eigen::VectorXd r  = Eigen::VectorXd::Random(M);

    Eigen::SparseMatrix<double> J = Jd.sparseView();

    for (double lambda = 0.; lambda < 20; lambda += 0.1) {
      double dphi;
      const auto x = solve_linear_ldlt(J, d, r, lambda, dphi);

      // test solution validity
      ASSERT_FALSE(x.hasNaN());

      Eigen::MatrixXd H = Jd.transpose() * Jd;
      H.diagonal() += lambda * d.cwiseAbs2();
      ASSERT_LE((H * x + Jd.transpose() * r).cwiseAbs().maxCoeff(), 1e-5);

      // test dphi
      const auto f_diff = [&](double var) -> double {
        const Eigen::VectorXd sol = solve_linear_ldlt(J, d, r, var);
        return d.cwiseProduct(sol).norm();
      };

      const auto [U, dphi_num] = diff::dr<1, diff::Type::Numerical>(f_diff, wrt(lambda));

      ASSERT_NEAR(dphi, dphi_num.x(), 1e-5);
    }
  }
}

TEST(TrustRegion, ReanalyzeChangedPattern)
{
  detail::Factorization<Eigen::SparseMatrix<double>> factor;
  const Eigen::Vector3d d = Eigen::Vector3d::Ones();
  const Eigen::Vector3d r(2., 1., -3.);
  // Change values, then move a nonzero without changing the number of entries.
  for (int column : {1, 1, 2, 1}) {
    Eigen::Matrix3d J = Eigen::Matrix3d::Identity();
    J(0, column) = 2. + column;
    for (double delta : {1., 5.}) {
      const Eigen::SparseMatrix<double> sparse = J.sparseView();
      const auto [step, lambda] = detail::trust_region_step(factor, sparse, d, r, delta);
      EXPECT_TRUE(step.isApprox(solve_linear_ldlt(J, d, r, lambda), 1e-12));
    }
  }
}

TEST(TrustRegion, ScalarStep)
{
  const Eigen::Vector2d J(3., 4.), r(1., 2.);
  const Eigen::Vector<double, 1> d{2.};
  const auto [dx, lambda] = solve_trust_region(J, d, r, 0.5);
  EXPECT_EQ(lambda, 2.);
  EXPECT_DOUBLE_EQ(dx(0), -11. / 33.);
}

TEST(TrustRegion, DenseRectangularStep)
{
  Eigen::MatrixXd J = Eigen::MatrixXd::Random(83, 21);
  J.col(5)          = J.col(3);
  J.col(9).setZero();
  const Eigen::VectorXd d = Eigen::VectorXd::LinSpaced(J.cols(), 0.5, 2.);
  const Eigen::VectorXd r = Eigen::VectorXd::Random(J.rows());
  const auto [dx, lambda] = solve_trust_region(J, d, r, 2.);
  const Eigen::VectorXd gradient = J.transpose() * (J * dx + r) + lambda * d.cwiseAbs2().cwiseProduct(dx);
  EXPECT_LT(gradient.norm(), 1e-10);
}
