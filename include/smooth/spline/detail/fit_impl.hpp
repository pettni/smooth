// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <cassert>
#include <ranges>

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include "../../manifolds/vector.hpp"
#include "../../optim.hpp"
#include "../fit.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace detail {

template<SplineSpec SS>
constexpr int splinespec_max_deriv()
{
  int ret = std::max<int>(0, SS::InnCnt);

  for (const auto & x : SS::LeftDeg) { ret = std::max(ret, x); }
  for (const auto & x : SS::RghtDeg) { ret = std::max(ret, x); }

  return ret;
}

// Each tangent coordinate has the same constraint and cost matrices. Solve all
// right-hand sides together, with one column per coordinate.
template<int Dim>
Eigen::Matrix<double, -1, Dim> fit_spline_coefficients(
  std::ranges::sized_range auto && dt_r, std::ranges::sized_range auto && dx_r, const SplineSpec auto & ss)
{
  using Coefficients = Eigen::Matrix<double, -1, Dim>;
  using namespace std::views;

  using SS = std::decay_t<decltype(ss)>;

  const std::size_t N = std::min(std::ranges::size(dt_r), std::ranges::size(dx_r));

  // coefficient layout is
  //   [ x0 x1   ...   Xn ]
  // where p_i(t) = \sum_k x_i[k] * b_{i,k}(t) defines p on [tvec(i), tvec(i+1)]

  static constexpr auto K = SS::Degree;
  static constexpr auto D = detail::splinespec_max_deriv<SS>();

  static_assert(K >= D, "K >= D");

  // Unconstrained constant and linear segments have known Bernstein coefficients.
  static constexpr bool unconstrained = SS::OptDeg < 0 && SS::LeftDeg.size() == 0 && SS::RghtDeg.size() == 0;
  if constexpr (unconstrained && K == 0 && SS::InnCnt == -1) {
    return Coefficients::Zero(static_cast<Eigen::Index>(N), Dim);
  } else if constexpr (unconstrained && K == 1 && SS::InnCnt == 0) {
    Coefficients coefficients = Coefficients::Zero(2 * static_cast<Eigen::Index>(N), Dim);
    Eigen::Index i = 1;
    for (const auto & dx : dx_r | take(static_cast<std::ptrdiff_t>(N))) {
      coefficients.row(i) = dx.transpose();
      i += 2;
    }
    return coefficients;
  }

  // compile-time matrix algebra
  static constexpr auto B_s    = polynomial_basis<PolynomialBasis::Bernstein, K>();
  static constexpr auto U0_s   = monomial_derivatives<K, D>(0.);
  static constexpr auto U1_s   = monomial_derivatives<K, D>(1.);
  static constexpr auto U0tB_s = U0_s * B_s;
  static constexpr auto U1tB_s = U1_s * B_s;

  Eigen::Map<const Eigen::Matrix<double, D + 1, K + 1, Eigen::RowMajor>> U0tB(U0tB_s[0].data());
  Eigen::Map<const Eigen::Matrix<double, D + 1, K + 1, Eigen::RowMajor>> U1tB(U1tB_s[0].data());

  // d:th derivative of basis polynomial at 0 (resp. 1) is now U0tB.row(d) * x (resp. U1tB.row(d) *
  // x), where x are the coefficients.

  const auto N_coef = static_cast<Eigen::Index>((K + 1) * N);
  const auto N_eq   = static_cast<Eigen::Index>(
    ss.LeftDeg.size()                                // left endpoint
    + N                                              // value left-segment
    + (SS::InnCnt >= 0 ? N : 0)                      // value rght-segment
    + (SS::InnCnt > 0 ? (N - 1) * (SS::InnCnt) : 0)  // derivative continuity
    + ss.RghtDeg.size());                            // right endpiont

  assert(N_coef >= N_eq);

  // CONSTRAINT MATRICES A, b

  Eigen::SparseMatrix<double, Eigen::ColMajor> A(N_eq, N_coef);
  Eigen::VectorXi A_pattern(N_coef);
  A_pattern.head(K + 1).setConstant(1 + ss.LeftDeg.size() + (SS::InnCnt >= 0 ? 1 + SS::InnCnt : 0));
  if (N >= 2) {
    A_pattern.segment(K + 1, (N - 2) * (K + 1)).setConstant(1 + (SS::InnCnt >= 0 ? 1 + 2 * SS::InnCnt : 0));
  }
  A_pattern.tail(K + 1).setConstant(1 + ss.RghtDeg.size() + (SS::InnCnt >= 0 ? 1 + SS::InnCnt : 0));
  A.reserve(A_pattern);

  Coefficients b = Coefficients::Zero(N_eq, Dim);

  // current inequality counter
  Eigen::Index M{0};

  // The basis uses normalized time u = t / dt, so d^k p / du^k = dt^k d^k p / dt^k.
  const auto first = std::ranges::begin(dt_r);
  const auto last  = std::ranges::next(first, static_cast<std::ranges::range_difference_t<decltype(dt_r)>>(N) - 1);

  // curve beg derivative constraints
  for (auto i = 0u; i < ss.LeftDeg.size(); ++i) {
    for (auto j = 0u; j < K + 1; ++j) { A.insert(M, j) = U0tB(ss.LeftDeg[i], j); }
    b.row(M++) = ss.left_values[i].template head<Dim>().transpose() * std::pow(*first, ss.LeftDeg[i]);
  }

  // interval beg + end value constraint
  for (const auto & [i, dx] : utils::zip(iota(0u, N), dx_r)) {
    for (auto j = 0u; j < K + 1; ++j) { A.insert(M, i * (K + 1) + j) = U0tB(0, j); }
    ++M;
    if (SS::InnCnt >= 0) {
      for (auto j = 0u; j < K + 1; ++j) { A.insert(M, i * (K + 1) + j) = U1tB(0, j); }
      b.row(M++) = dx.transpose();
    }
  }

  // inner derivative continuity constraint
  for (const auto & [k, dt, dt_next] : utils::zip(iota(0u, N - 1), dt_r, dt_r | drop(1))) {
    for (int d = 1; d <= SS::InnCnt; ++d) {
      const double fac1 = 1. / std::pow(dt, d);
      const double fac2 = 1. / std::pow(dt_next, d);
      for (auto j = 0u; j < K + 1; ++j) {
        A.insert(M, k * (K + 1) + j)       = U1tB(d, j) * fac1;
        A.insert(M, (k + 1) * (K + 1) + j) = -U0tB(d, j) * fac2;
      }
      ++M;
    }
  }

  // curve end derivative constraints
  for (auto i = 0u; i < ss.RghtDeg.size(); ++i) {
    for (auto j = 0u; j < K + 1; ++j) {
      A.insert(M, static_cast<Eigen::Index>((K + 1) * (N - 1) + j)) = U1tB(ss.RghtDeg[i], j);
    }
    b.row(M++) = ss.rght_values[i].template head<Dim>().transpose() * std::pow(*last, ss.RghtDeg[i]);
  }

  A.prune(1e-9);  // there are typically a lot of zeros (depends on basis)..
  A.makeCompressed();

  if constexpr (SS::OptDeg < 0) {
    // No optimization, solve directly
    assert(N_eq == N_coef);
    Eigen::SparseLU<decltype(A)> lu(A);
    return lu.solve(b);
  } else {
    static_assert(K >= SS::OptDeg, "K >= OptDeg");

    // COST MATRIX P

    // with q = SS::OptDeg the cost function is ∫ | p^{(q)} (t) |^2 dt,  t : 0 -> T,
    // or (1 / T)^{2q - 1} ∫ | p^{(q)} (u) |^2 du,  u : 0 -> 1
    //
    // p(u) = u^{(q)}^T B x, so p^{(q)} (u)^2 = x' B' u^{(q)}' u^{(q)} B x
    //
    // Let M = \int_{0}^1 u^{(q)} u^{(q)}' du   u : 0 -> 1, then the cost matrix P
    // is (1 / T)^{2q - 1} * B' * M * B

    static constexpr auto Mmat                              = monomial_integral<K, SS::OptDeg, double>();
    static constexpr StaticMatrix<double, K + 1, K + 1> P_s = B_s.transpose() * Mmat * B_s;

    Eigen::Map<const Eigen::Matrix<double, K + 1, K + 1, Eigen::RowMajor>> P(P_s[0].data());

    // SOLVE QP

    // We solve
    //   min_{x : Ax = b}  (1/2) x' Q x
    // by solving the KKT equations
    //   [Q A'; A 0] [x; l] =   [0; b]
    // via LDLt factorization

    Eigen::SparseMatrix<double> H(N_coef + N_eq, N_coef + N_eq);

    Eigen::Matrix<int, -1, 1> H_pattern(N_coef + N_eq);
    for (auto i = 0u; i != N_coef; ++i) { H_pattern(i) = (K + 1) + A.outerIndexPtr()[i + 1] - A.outerIndexPtr()[i]; }
    H_pattern.tail(N_eq).setZero();

    H.reserve(H_pattern);

    for (const auto & [i, dt] : utils::zip(iota(0u), dt_r | take(int64_t(N)))) {
      const double fac = std::pow(dt, 1 - 2 * SS::OptDeg);
      for (auto ki = 0u; ki != K + 1; ++ki) {
        for (auto kj = 0u; kj != K + 1; ++kj) {
          H.insert(i * (K + 1) + ki, i * (K + 1) + kj) = (ki == kj ? 1e-6 : 0.) + fac * P(ki, kj);
        }
      }
    }

    for (auto col = 0u; col != N_coef; ++col) {
      for (typename decltype(A)::InnerIterator it(A, col); it; ++it) {
        H.insert(N_coef + it.index(), col) = it.value();
      }
    }

    H.makeCompressed();

    Coefficients rhs(N_coef + N_eq, Dim);
    rhs.topRows(N_coef).setZero();
    rhs.bottomRows(N_eq) = b;

    const Eigen::SimplicialLDLT<decltype(H), Eigen::Lower> ldlt(H);
    return ldlt.solve(rhs).topRows(N_coef);
  }
}

}  // namespace detail

Eigen::VectorXd
fit_spline_1d(std::ranges::sized_range auto && dt_r, std::ranges::sized_range auto && dx_r, const SplineSpec auto & ss)
{
  auto displacements = dx_r | std::views::transform([](double dx) { return Eigen::Vector<double, 1>{dx}; });
  return detail::fit_spline_coefficients<1>(dt_r, displacements, ss);
}

auto fit_spline(
  std::ranges::random_access_range auto && ts, std::ranges::random_access_range auto && gs, const SplineSpec auto & ss)
{
  using namespace std::views;

  using SS = std::decay_t<decltype(ss)>;
  using G  = PlainObject<std::ranges::range_value_t<std::decay_t<decltype(gs)>>>;

  assert(std::ranges::adjacent_find(ts, std::ranges::greater_equal()) == ts.end());

  static constexpr auto K = SS::Degree;
  const auto N            = std::min(std::ranges::size(ts), std::ranges::size(gs));

  assert(N >= 2);

  static constexpr auto sub     = [](const auto & x1, const auto & x2) { return x2 - x1; };
  static constexpr auto sub_lie = [](const auto & x1, const auto & x2) { return rminus(x2, x1); };

  auto dts = ts | utils::views::pairwise_transform(sub);
  auto dgs = gs | utils::views::pairwise_transform(sub_lie);

  const auto coefficients = detail::fit_spline_coefficients<Dof<G>>(dts, dgs, ss);
  const auto V            = coefficients.transpose();

  Spline<K, G> ret;
  ret.reserve(N);

  for (const auto & [i, dt, g, g_next] : utils::zip(iota(0u), dts, gs, gs | drop(1))) {
    // spline is in cumulative form, need to get cumulative coefficients
    Eigen::Matrix<double, Dof<G>, K> cum_coefs =
      V.template block<Dof<G>, K>(0, i * (K + 1) + 1) - V.template block<Dof<G>, K>(0, i * (K + 1));

    if constexpr (K > 2) {
      // modify segment to ensure it is interpolating
      // want exp(v1) * ... * exp(vK) = inv(g) * gnext
      auto mid = K / 2;

      G midval = composition<G>(::smooth::inverse<G>(g), g_next);
      for (auto k = 0; k < mid; ++k) { midval = composition<G>(::smooth::exp<G>(-cum_coefs.col(k)), midval); }
      for (auto k = K - 1; k > mid; --k) { midval = composition<G>(midval, ::smooth::exp<G>(-cum_coefs.col(k))); }
      cum_coefs.col(mid) = ::smooth::log<G>(midval);
    }

    detail::SplineBuilder::append<K, G>(ret, dt, std::move(cum_coefs), g, g_next);
  }

  return ret;
}

auto fit_spline_cubic(std::ranges::range auto && ts, std::ranges::range auto && gs)
{
  using G = std::ranges::range_value_t<std::decay_t<decltype(gs)>>;
  return fit_spline(
    std::forward<decltype(ts)>(ts), std::forward<decltype(gs)>(gs), spline_specs::FixedDerCubic<G, 2, 2>{});
}

namespace detail {

/**
 * @brief Objective struct for Bspline fitting with analytic jacobian.
 */
template<int K, std::ranges::range Rs, std::ranges::range Rg>
struct fit_bspline_objective
{
  /// @brief LIe group
  using G = std::ranges::range_value_t<Rg>;

  // \cond
  Rs ts;
  Rg gs;

  double t0, t1, dt;

  Eigen::Index NumData, NumPts;

  static constexpr auto M_s = polynomial_cumulative_basis<PolynomialBasis::Bspline, K>();
  inline static const Eigen::Map<const Eigen::Matrix<double, K + 1, K + 1, Eigen::RowMajor>> M =
    Eigen::Map<const Eigen::Matrix<double, K + 1, K + 1, Eigen::RowMajor>>(M_s[0].data());
  // \endcond

  /// @brief Constructor
  fit_bspline_objective(std::ranges::range auto && tsin, std::ranges::range auto && gsin, double dtin)
      : ts(std::forward<decltype(tsin)>(tsin)), gs(std::forward<decltype(gsin)>(gsin)), dt(dtin)
  {
    // Residuals use only paired samples. Use the same prefix for the knot domain.
    NumData = static_cast<Eigen::Index>(std::min(std::ranges::size(ts), std::ranges::size(gs)));
    assert(NumData > 0 && dt > 0);
    t0 = *std::ranges::begin(ts);
    t1 = *std::ranges::next(std::ranges::begin(ts), NumData - 1);
    // The final sample needs K + 1 points starting at the same index used during evaluation.
    NumPts  = static_cast<Eigen::Index>(K + static_cast<Eigen::Index>((t1 - t0) / dt) + 1);
  }

  /// @brief Objective function
  Eigen::VectorXd operator()(const std::vector<G> & var) const
  {
    using namespace std::views;

    Eigen::VectorXd ret(Dof<G> * NumData);

    for (const auto & [i, t, gi] : utils::zip(iota(0u), ts, gs)) {
      const int64_t istar = static_cast<int64_t>((t - t0) / dt);
      const double u      = (t - t0 - static_cast<double>(istar) * dt) / dt;

      // gcc 11.1 bug can't handle uint64_t
      const auto g = cspline_eval_gs<K>(var | drop(istar) | take(int64_t(K + 1)), M, u);

      ret.segment<Dof<G>>(i * Dof<G>) = rminus(g, gi);
    }

    return ret;
  }

  // The analytic Jacobian already needs every residual for dr_expinv.
  friend auto linearize(diff::detail::LinearizeTag, const fit_bspline_objective & obj, const auto & args)
  {
    Eigen::VectorXd residual(Dof<G> * obj.NumData);
    auto J = obj.evaluate_jacobian(std::get<0>(args), &residual);
    return std::make_tuple(std::move(residual), std::move(J));
  }

  Eigen::SparseMatrix<double> jacobian(const std::vector<G> & var) const
  {
    return evaluate_jacobian(var, nullptr);
  }

private:
  Eigen::SparseMatrix<double> evaluate_jacobian(const std::vector<G> & var, Eigen::VectorXd * residual) const
  {
    using namespace std::views;

    Eigen::SparseMatrix<double, Eigen::RowMajor> Jac;
    Jac.resize(Dof<G> * NumData, Dof<G> * NumPts);
    Jac.reserve(Eigen::Matrix<int, -1, 1>::Constant(Dof<G> * NumData, Dof<G> * (K + 1)));

    for (const auto & [i, t, gi] : utils::zip(iota(0u), ts, gs)) {
      const int64_t istar = static_cast<int64_t>((t - t0) / dt);
      const double u      = (t - t0 - static_cast<double>(istar) * dt) / dt;

      // gcc 11.1 bug can't handle uint64_t
      const auto points = var | drop(istar) | take(int64_t(K + 1));
      const auto [dg_dgs, product] =
        cspline_jacobian_and_product<K, decltype(points) &, G>(points, M, u, {}, {});
      const Tangent<G> resi = rminus(composition(points.front(), product), gi);
      if (residual) { residual->segment<Dof<G>>(i * Dof<G>) = resi; }

      const Eigen::Matrix<double, Dof<G>, Dof<G>> d_resi_vali          = dr_expinv<G>(resi);
      const Eigen::Matrix<double, Dof<G>, (K + 1) * Dof<G>> d_resi_pts = d_resi_vali * dg_dgs;

      for (auto r = 0u; r != Dof<G>; ++r) {
        for (auto c = 0u; c != Dof<G> * (K + 1); ++c) {
          Jac.insert(i * Dof<G> + r, istar * Dof<G> + c) = d_resi_pts(r, c);
        }
      }
    }

    Jac.makeCompressed();

    return Jac;
  }
};

}  // namespace detail

template<int K>
auto fit_bspline(std::ranges::range auto && ts, std::ranges::range auto && gs, const double dt)
{
  using namespace std::views;
  using G = PlainObject<std::ranges::range_value_t<std::decay_t<decltype(gs)>>>;

  assert(std::ranges::adjacent_find(ts, std::ranges::greater_equal()) == ts.end());

  using obj_t = detail::fit_bspline_objective<K, decltype(ts), decltype(gs)>;

  obj_t obj(std::forward<decltype(ts)>(ts), std::forward<decltype(gs)>(gs), dt);

  // create optimization variable
  std::vector<G> ctrl_pts(static_cast<std::size_t>(obj.NumPts));

  // create initial guess
  auto t_iter = std::ranges::begin(ts);
  auto g_iter = std::ranges::begin(gs);
  const auto t_end = t_iter + obj.NumData;
  for (auto i = 0u; i != obj.NumPts; ++i) {
    const double t_target = obj.t0 + (i - static_cast<double>(K - 1) / 2) * dt;
    while (t_iter + 1 < t_end && std::abs(t_target - *(t_iter + 1)) < std::abs(t_target - *t_iter)) {
      ++t_iter;
      ++g_iter;
    }
    ctrl_pts[i] = *g_iter;
  }

  // fit to data with loose convergence criteria
  const MinimizeOptions opts{
    .ptol     = 1e-3,
    .ftol     = 1e-3,
    .max_iter = 10,
    .verbose  = false,
  };
  minimize<diff::Type::Analytic>(obj, smooth::wrt(ctrl_pts), opts);

  return BSpline<K, G>(obj.t0, dt, std::move(ctrl_pts));
}

SMOOTH_END_NAMESPACE
