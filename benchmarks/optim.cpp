#include <tuple>
#include <type_traits>
#include <utility>

#include <smooth/optim.hpp>

#include "bench.hpp"

namespace {

using Eigen::Index;
using Eigen::VectorXd;
using Sparse = Eigen::SparseMatrix<double>;

// Each adjacent pair contributes [x_i^2 - 1, x_{i+1} - x_i].
constexpr Index n = 32;

template<class Matrix>
struct Chain
{
  static Eigen::Vector2d residual(const VectorXd & x, Index i) { return {x[i] * x[i] - 1., x[i + 1] - x[i]}; }

  VectorXd operator()(const VectorXd & x) const
  {
    VectorXd r(2 * (n - 1));
    for (Index i = 0; i < n - 1; ++i) { r.segment<2>(2 * i) = residual(x, i); }
    return r;
  }

  auto value_and_jacobian(const VectorXd & x) const
  {
    Matrix J(2 * (n - 1), n);
    if constexpr (std::is_same_v<Matrix, Sparse>) {
      J.reserve(Eigen::VectorXi::Constant(n, 3));
    } else {
      J.setZero();
    }
    for (Index i = 0; i < n - 1; ++i) {
      J.coeffRef(2 * i, i)         = 2 * x[i];
      J.coeffRef(2 * i + 1, i)     = -1.;
      J.coeffRef(2 * i + 1, i + 1) = 1.;
    }
    if constexpr (std::is_same_v<Matrix, Sparse>) { J.makeCompressed(); }
    return std::make_tuple((*this)(x), std::move(J));
  }

  void linearize(smooth::BlockAccumulator & out, const VectorXd & x) const
  {
    for (Index i = 0; i < n - 1; ++i) {
      const Eigen::Matrix2d J{{2 * x[i], 0.}, {-1., 1.}};
      out.add(residual(x, i), J, std::array{i, i + 1});
    }
  }
};

void optimize(const Benchmark & bench, auto objective)
{
  const VectorXd start = VectorXd::LinSpaced(n, 0.5, 1.5);
  VectorXd x           = start;
  auto solve           = [&](std::size_t) {
    x                 = start;
    const auto result = smooth::minimize<smooth::diff::Type::Analytic>(objective, smooth::wrt(x));
    check(result.status != smooth::SolveResult::Status::MaxIters, "optimizer failed to converge");
    return x.sum();
  };
  solve(0);
  check(x.isApprox(VectorXd::Ones(n), 1e-7), "wrong chain solution");
  bench.measure(100, solve);
}

}  // namespace

void optim_dense(const Benchmark & bench) { optimize(bench, Chain<Eigen::MatrixXd>{}); }
void optim_sparse(const Benchmark & bench) { optimize(bench, Chain<Sparse>{}); }
void optim_block(const Benchmark & bench)
{
  Chain<Eigen::MatrixXd> chain;
  optimize(bench, smooth::block_objective(chain));
}
