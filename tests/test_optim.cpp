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
  detail::NormalEquations<Eigen::SparseMatrix<double>> equations;
  const Eigen::Vector3d d = Eigen::Vector3d::Ones();
  const Eigen::Vector3d r(2., 1., -3.);
  // Change values, then move a nonzero without changing the number of entries.
  for (int column : {1, 1, 2, 1}) {
    Eigen::Matrix3d J = Eigen::Matrix3d::Identity();
    J(0, column) = 2. + column;
    equations.update(J.sparseView(), r);
    for (double lambda : {1., 1e25, 0.2}) {
      const auto step = equations.solve(d, lambda);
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

TEST(TrustRegion, RetryWithEmptySparseColumn)
{
  detail::NormalEquations<Eigen::SparseMatrix<double>> equations;
  Eigen::MatrixXd J = Eigen::MatrixXd::Random(12, 4);
  J.col(1).setZero();
  const Eigen::VectorXd r = Eigen::VectorXd::Random(J.rows());
  const Eigen::VectorXd d = Eigen::VectorXd::LinSpaced(J.cols(), 0.5, 2.);
  EXPECT_TRUE(equations.update(J.sparseView(), r).isApprox(J.colwise().squaredNorm().transpose()));
  for (double lambda : {1e24, 0.25, 8.}) {
    EXPECT_TRUE(equations.solve(d, lambda).isApprox(solve_linear_ldlt(J, d, r, lambda), 1e-12));
  }
}

TEST(TrustRegion, SparseGramPreservesStructure)
{
  Eigen::SparseMatrix<double> J(12, 4), H;
  // The last column is empty. The first two columns cancel exactly,
  // and the explicit zero in column 2 must still contribute to the pattern.
  for (int i = 0; i < 8; ++i) {
    J.insert(i, 0) = 1.;
    J.insert(i, 1) = i % 2 == 0 ? 1. : -1.;
  }
  J.insert(0, 2) = 0.;
  detail::SparseGram<double> gram;
  gram.compute(H, J);
  EXPECT_TRUE(H.isCompressed());
  EXPECT_EQ(H.nonZeros(), 7);
  EXPECT_EQ(H.coeff(1, 0), 0.);
  EXPECT_EQ(H.coeff(3, 3), 0.);
  EXPECT_TRUE(
    Eigen::MatrixXd(H).isApprox(Eigen::MatrixXd(J.transpose() * J).triangularView<Eigen::Lower>().toDenseMatrix()));

  J.makeCompressed();
  J.coeffRef(0, 1) = 3.;
  gram.compute(H, J);
  EXPECT_EQ(H.coeff(1, 0), 2.);
  EXPECT_EQ(H.nonZeros(), 7);
}

TEST(TrustRegion, SparseGramChangingShapeAndPattern)
{
  detail::NormalEquations<Eigen::SparseMatrix<double>> equations;
  for (int rows : {30, 5, 21, 30}) {
    Eigen::MatrixXd J = Eigen::MatrixXd::Random(rows, 6);
    J.col(1).setZero();
    J.topRows(rows / 2).col(3).setZero();
    const Eigen::SparseMatrix<double> sparse = J.sparseView();
    const Eigen::VectorXd r                  = Eigen::VectorXd::Random(rows);
    const Eigen::VectorXd d                  = Eigen::VectorXd::Ones(J.cols());
    EXPECT_TRUE(equations.update(sparse, r).isApprox(J.colwise().squaredNorm().transpose()));
    for (double lambda : {0.1, 1e20, 1.}) {
      EXPECT_TRUE(equations.solve(d, lambda).isApprox(solve_linear_ldlt(J, d, r, lambda), 1e-12));
    }
  }
}
