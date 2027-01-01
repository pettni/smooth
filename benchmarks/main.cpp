#include <charconv>

#include <smooth/diff.hpp>
#include <smooth/se3.hpp>
#include <smooth/spline/cumulative_spline.hpp>

#include "bench.hpp"

namespace {

using namespace smooth;
using Twist = Tangent<SE3d>;

Twist twist(std::size_t i)
{
  const double t = static_cast<double>(i) / 64.;
  return {0.2 + t, -0.3, t * t, 0.1, t - 0.5, 0.4 - t * t};
}

template<bool Exponential>
void lie(const Benchmark & bench)
{
  std::array<Twist, 64> twists;
  std::array<SE3d, 64> poses;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    twists[i] = twist(i);
    poses[i]  = SE3d::exp(twists[i]);
    check(poses[i].log().isApprox(twists[i], 1e-12), "SE3 exp/log mismatch");
  }
  if constexpr (Exponential) {
    bench.measure(100000, [&](std::size_t i) { return SE3d::exp(twists[i % twists.size()]).coeffs().sum(); });
  } else {
    bench.measure(100000, [&](std::size_t i) { return poses[i % poses.size()].log().sum(); });
  }
}

struct TransformPoint
{
  Eigen::Vector3d point{1., -0.5, 2.};

  Eigen::Vector3d operator()(const SE3d & g) const { return g * point; }
  auto value_and_jacobian(const SE3d & g) const { return std::make_pair(g * point, g.dr_action(point)); }
};

template<diff::Type Method>
void differentiate(const Benchmark & bench)
{
  const TransformPoint f;
  std::array<SE3d, 64> poses;
  for (std::size_t i = 0; i < poses.size(); ++i) {
    poses[i]          = SE3d::exp(twist(i));
    const auto [y, J] = diff::dr<1, diff::Type::Numerical>(f, wrt(poses[i]));
    const auto [z, A] = diff::dr<1, diff::Type::Analytic>(f, wrt(poses[i]));
    check(y.isApprox(z) && J.isApprox(A, 1e-6), "point action derivative mismatch");
  }
  bench.measure(Method == diff::Type::Numerical ? 20000 : 200000, [&](std::size_t i) {
    const auto [y, J] = diff::dr<1, Method>(f, wrt(poses[i % poses.size()]));
    return y.sum() + J.sum();
  });
}

template<bool Jacobian>
void spline(const Benchmark & bench)
{
  constexpr auto basis = polynomial_cumulative_basis<PolynomialBasis::Bspline, 3>();
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> M(basis[0].data());
  const std::array knots{SE3d::exp(twist(0)), SE3d::exp(twist(22)), SE3d::exp(twist(41)), SE3d::exp(twist(63))};
  // Cumulative cubic B-spline weights at the midpoint.
  auto expected = knots[0];
  constexpr std::array weights{47. / 48., 0.5, 1. / 48.};
  for (std::size_t j = 0; j < weights.size(); ++j) { expected *= SE3d::exp(weights[j] * (knots[j + 1] - knots[j])); }
  SplineJacobian<SE3d, 3> J;
  auto evaluate = [&](double u) {
    if constexpr (Jacobian) {
      return cspline_eval_gs<3>(knots, M, u, {.dg = J});
    } else {
      return cspline_eval_gs<3>(knots, M, u);
    }
  };
  const auto value = evaluate(0.5);
  check(value.isApprox(expected, 1e-12), "spline midpoint mismatch");
  if constexpr (Jacobian) {
    constexpr double h = 1e-6;
    for (Eigen::Index j = 0; j < J.cols(); ++j) {
      auto perturbed   = knots;
      const auto k     = static_cast<std::size_t>(j / 6);
      perturbed[k]     = knots[k] + h * Twist::Unit(j % 6);
      const auto delta = cspline_eval_gs<3>(perturbed, M, 0.5) - value;
      check((J.col(j) - delta / h).norm() < 1e-6, "spline Jacobian mismatch");
    }
  }

  bench.measure(Jacobian ? 2000 : 10000, [&](std::size_t i) {
    const auto pose = evaluate(static_cast<double>(i % 64) / 64.);
    return pose.coeffs().sum() + (Jacobian ? J.sum() : 0.);
  });
}

struct Case
{
  std::string_view name;
  void (*run)(const Benchmark &);
};

constexpr Case cases[]{
  {"se3_exp", lie<true>},
  {"se3_log", lie<false>},
  {"diff_numerical", differentiate<diff::Type::Numerical>},
  {"diff_analytic", differentiate<diff::Type::Analytic>},
  {"spline_value", spline<false>},
  {"spline_value_jacobian", spline<true>},
  {"optim_dense", optim_dense},
  {"optim_sparse", optim_sparse},
  {"optim_block", optim_block},
};

}  // namespace

int main(int argc, char ** argv)
try {
  const std::string_view filter = argc > 1 ? argv[1] : "";
  if (argc == 2 && filter == "--list") {
    for (const auto & test : cases) { std::cout << test.name << '\n'; }
    return 0;
  }
  check(argc <= 3, "usage: smooth_benchmarks [--list | case [calls]]");
  std::size_t calls = 0;
  if (argc == 3) {
    const std::string_view count = argv[2];
    const auto last              = count.data() + count.size();
    const auto [end, ec]         = std::from_chars(count.data(), last, calls);
    check(ec == std::errc{} && end == last && calls > 0, "expected a positive call count");
  }
  bool matched = false;
  for (const auto & [name, run] : cases) {
    if (argc > 1 && filter != name) { continue; }
    matched = true;
    run({name, calls});
  }
  check(matched, "unknown benchmark (see --list)");
} catch (const std::exception & error) {
  std::cerr << error.what() << '\n';
  return 1;
}
