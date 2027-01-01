// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include "../cumulative_spline.hpp"

SMOOTH_BEGIN_NAMESPACE

template<int K, LieGroup G>
  requires(K > 0)
G cspline_eval_vs(
  std::ranges::sized_range auto && vs,
  const MatrixType auto & Bcum,
  Scalar<G> u,
  OptTangent<G> vel,
  OptTangent<G> acc,
  OptTangent<G> jer) noexcept
{
  assert(std::ranges::size(vs) == K);
  assert(Bcum.cols() == K + 1);
  assert(Bcum.rows() == K + 1);

  assert(!acc.has_value() || vel.has_value());  // need vel for computation
  assert(!jer.has_value() || acc.has_value());  // need acc for computation

  const auto U = monomial_derivatives<K, 3, Scalar<G>>(u);

  Eigen::Map<const Eigen::Vector<Scalar<G>, K + 1>> uvec(U[0].data());
  Eigen::Map<const Eigen::Vector<Scalar<G>, K + 1>> duvec(U[1].data());
  Eigen::Map<const Eigen::Vector<Scalar<G>, K + 1>> d2uvec(U[2].data());
  Eigen::Map<const Eigen::Vector<Scalar<G>, K + 1>> d3uvec(U[3].data());

  if (vel.has_value()) { vel.value().setZero(); }
  if (acc.has_value()) { acc.value().setZero(); }
  if (jer.has_value()) { jer.value().setZero(); }

  G g = Identity<G>(dof(*std::ranges::cbegin(vs)));

  for (const auto & [j, vj] : utils::zip(std::views::iota(1u), vs)) {
    const Scalar<G> Bj = uvec.dot(Bcum.col(j));
    const G exp_Bt_v   = ::smooth::exp<G>(Bj * vj);
    g                  = composition(g, exp_Bt_v);
    if (vel.has_value()) {
      const Scalar<G> dBj = duvec.dot(Bcum.col(j));
      const auto Adj      = Ad(inverse(exp_Bt_v));
      vel.value().applyOnTheLeft(Adj);
      vel.value().noalias() += dBj * vj;
      if (acc.has_value()) {
        const Scalar<G> d2Bj            = d2uvec.dot(Bcum.col(j));
        const Tangent<G> vel_bracket_vj = ad<G>(vel.value()) * vj;
        acc.value().applyOnTheLeft(Adj);
        acc.value().noalias() += dBj * vel_bracket_vj;
        acc.value().noalias() += d2Bj * vj;
        if (jer.has_value()) {
          const Scalar<G> d3Bj = d3uvec.dot(Bcum.col(j));
          jer.value().applyOnTheLeft(Adj);
          jer.value().noalias() += 2 * dBj * ad<G>(acc.value()) * vj;
          jer.value().noalias() -= dBj * dBj * ad<G>(vel_bracket_vj) * vj;
          jer.value().noalias() += d2Bj * vel_bracket_vj;
          jer.value().noalias() += d3Bj * vj;
        }
      }
    }
  }

  return g;
}

namespace detail {

// Differentiate the product one factor at a time. Knot evaluation also needs
// the product itself for the direct contribution of the first knot.
template<int K, LieGroup G>
SplineJacobian<G, K - 1> cspline_increment_jacobians(
  std::ranges::sized_range auto && vs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptSplineJacobian<G, K - 1> dv,
  OptSplineJacobian<G, K - 1> da,
  G * product,
  OptTangent<G> vel,
  OptTangent<G> acc,
  OptTangent<G> jer) noexcept
{
  assert(std::ranges::size(vs) == K);
  assert(Bcum.cols() == K + 1 && Bcum.rows() == K + 1);
  assert(!da || dv);

  constexpr int N     = Dof<G>;
  const bool need_acc = acc || jer || da;
  const bool need_vel = vel || need_acc || dv;
  const int order     = jer ? 3 : need_acc ? 2 : need_vel ? 1 : 0;
  Eigen::Matrix<Scalar<G>, K + 1, 4> U;
  for (int i = 0; i <= order; ++i) {
    const auto row = monomial_derivative<K>(u, static_cast<std::size_t>(i));
    U.col(i)       = Eigen::Map<const Eigen::Vector<Scalar<G>, K + 1>>(row[0].data());
  }

  SplineJacobian<G, K - 1> dg;
  Tangent<G> v, a;
  if (need_vel) { v.setZero(); }
  if (need_acc) { a.setZero(); }
  if (jer) { jer->setZero(); }

  if constexpr (IsCommutative<G>) {
    dg.setZero();
    if (dv) { dv->setZero(); }
    if (da) { da->setZero(); }
  }

  for (const auto & [j, vj] : utils::zip(std::views::iota(1), vs)) {
    const auto offset   = (j - 1) * N;
    const Scalar<G> B   = U.col(0).dot(Bcum.col(j));
    const Scalar<G> dB  = need_vel ? U.col(1).dot(Bcum.col(j)) : Scalar<G>(0);
    const Scalar<G> ddB = need_acc ? U.col(2).dot(Bcum.col(j)) : Scalar<G>(0);
    auto D              = dg.template middleCols<N>(offset);

    if constexpr (IsCommutative<G>) {
      D.diagonal().setConstant(B);
      if (dv) { dv->template middleCols<N>(offset).diagonal().setConstant(dB); }
      if (da) { da->template middleCols<N>(offset).diagonal().setConstant(ddB); }
      if (product) { *product = composition(*product, ::smooth::exp<G>(B * vj)); }
      if (vel) { v += dB * vj; }
      if (acc) { a += ddB * vj; }
      if (jer) { *jer += U.col(3).dot(Bcum.col(j)) * vj; }
    } else {
      const Tangent<G> bv = B * vj;
      const G factor      = ::smooth::exp<G>(bv);
      if (product) { *product = composition(*product, factor); }
      D = B * dr_exp<G>(bv);

      // Transport previous columns and time derivatives into the new frame.
      // In this frame the same right Jacobian D differentiates every transport.
      if (offset > 0) {
        const auto A = Ad(inverse(factor));
        for (int k = 0; k < offset; k += N) {
          dg.template middleCols<N>(k).applyOnTheLeft(A);
          if (dv) { dv->template middleCols<N>(k).applyOnTheLeft(A); }
          if (da) { da->template middleCols<N>(k).applyOnTheLeft(A); }
        }
        if (need_vel) { v.applyOnTheLeft(A); }
        if (need_acc) { a.applyOnTheLeft(A); }
        if (jer) { jer->applyOnTheLeft(A); }
      }

      if (dv) {
        auto V      = dv->template middleCols<N>(offset);
        V.noalias() = ad<G>(v) * D;
        V.diagonal().array() += dB;
      }
      if (need_vel) { v += dB * vj; }

      if (da) {
        auto H      = da->template middleCols<N>(offset);
        H.noalias() = ad<G>(a) * D;
        H += dB * ad<G>(v);
        H.diagonal().array() += ddB;
        const TangentMap<G> bracket = dB * ad<G>(vj);
        for (int k = 0; k <= offset; k += N) {
          da->template middleCols<N>(k).noalias() -= bracket * dv->template middleCols<N>(k);
        }
      }
      if (need_acc) {
        const Tangent<G> bracket = ad<G>(v) * vj;
        a += dB * bracket + ddB * vj;
        if (jer) {
          jer->noalias() += 2 * dB * ad<G>(a) * vj;
          jer->noalias() -= dB * dB * ad<G>(bracket) * vj;
          *jer += ddB * bracket + U.col(3).dot(Bcum.col(j)) * vj;
        }
      }
    }
  }
  if (vel) { *vel = v; }
  if (acc) { *acc = a; }
  return dg;
}

}  // namespace detail

template<int K, LieGroup G>
  requires(K > 0)
SplineJacobian<G, K - 1> cspline_eval_dg_dvs(
  std::ranges::sized_range auto && vs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptSplineJacobian<G, K - 1> dvel_dvs,
  OptSplineJacobian<G, K - 1> dacc_dvs) noexcept
{ return detail::cspline_increment_jacobians<K, G>(vs, Bcum, u, dvel_dvs, dacc_dvs, nullptr, {}, {}, {}); }

template<int K, std::ranges::sized_range R, LieGroup G>
  requires(K > 0)
G cspline_eval_gs(
  R && gs, const MatrixType auto & Bcum, Scalar<G> u, OptTangent<G> vel, OptTangent<G> acc, OptTangent<G> jer) noexcept
{
  assert(std::ranges::size(gs) == K + 1);

  static constexpr auto sub = [](const auto & x1, const auto & x2) { return rminus(x2, x1); };
  const auto vs             = gs | utils::views::pairwise_transform(sub);

  return composition(*std::ranges::begin(gs), cspline_eval_vs<K, G>(vs, Bcum, u, vel, acc, jer));
}

namespace detail {

template<bool WithValue, int K, LieGroup G>
auto cspline_knot_jacobians(
  std::ranges::sized_range auto && gs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptSplineJacobian<G, K> dvel_dgs,
  OptSplineJacobian<G, K> dacc_dgs,
  OptTangent<G> vel = {},
  OptTangent<G> acc = {},
  OptTangent<G> jer = {}) noexcept
{
  assert(std::ranges::size(gs) == K + 1);

  std::array<Tangent<G>, static_cast<std::size_t>(K)> vs;
  auto it       = std::ranges::begin(gs);
  const G first = *it;
  G previous    = first;
  for (auto & v : vs) {
    const auto & next = *++it;
    v                 = rminus(next, previous);
    previous          = next;
  }

  G exp_series = Identity<G>();
  SplineJacobian<G, K - 1> dvel_dvs, dacc_dvs;
  OptSplineJacobian<G, K - 1> dv, da;
  if (dvel_dgs || dacc_dgs) { dv = dvel_dvs; }
  if (dacc_dgs) { da = dacc_dvs; }
  const auto dg_dvs = cspline_increment_jacobians<K, G>(vs, Bcum, u, dv, da, &exp_series, vel, acc, jer);

  // Chain the increment derivatives through log(g[j]^-1 g[j+1]).
  constexpr int N = Dof<G>;
  SplineJacobian<G, K> dg_dgs;
  dg_dgs.template leftCols<N>().setZero();
  if (dvel_dgs) { dvel_dgs->template leftCols<N>().setZero(); }
  if (dacc_dgs) { dacc_dgs->template leftCols<N>().setZero(); }

  int offset = 0;
  for (const auto & vj : vs) {
    const TangentMap<G> right = dr_expinv<G>(vj);
    const TangentMap<G> left  = right - ad<G>(vj);
    // Each knot receives a contribution from its left increment first.
    const auto accumulate = [&](auto & out, const auto & in) {
      const auto block = in.template middleCols<N>(offset);
      out.template middleCols<N>(offset).noalias() -= block * left;
      out.template middleCols<N>(offset + N).noalias() = block * right;
    };
    accumulate(dg_dgs, dg_dvs);
    if (dvel_dgs) { accumulate(*dvel_dgs, dvel_dvs); }
    if (dacc_dgs) { accumulate(*dacc_dgs, dacc_dvs); }
    offset += N;
  }

  // g also depends on g0 directly (in addition to through v1)
  dg_dgs.template leftCols<Dof<G>>() += Ad(inverse(exp_series));

  if constexpr (WithValue) {
    return std::make_pair(composition(first, exp_series), std::move(dg_dgs));
  } else {
    return dg_dgs;
  }
}

}  // namespace detail

template<int K, std::ranges::sized_range R, LieGroup G>
  requires(K > 0)
SplineJacobian<G, K> cspline_eval_dg_dgs(
  R && gs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptSplineJacobian<G, K> dvel_dgs,
  OptSplineJacobian<G, K> dacc_dgs) noexcept
{ return detail::cspline_knot_jacobians<false, K, G>(gs, Bcum, u, dvel_dgs, dacc_dgs); }

template<int K, std::ranges::sized_range R, LieGroup G>
  requires(K > 0)
std::pair<G, SplineJacobian<G, K>> cspline_eval_gs_with_jacobian(
  R && gs,
  const MatrixType auto & Bcum,
  const Scalar<G> & u,
  OptTangent<G> vel,
  OptTangent<G> acc,
  OptTangent<G> jer,
  OptSplineJacobian<G, K> dvel_dgs,
  OptSplineJacobian<G, K> dacc_dgs) noexcept
{ return detail::cspline_knot_jacobians<true, K, G>(gs, Bcum, u, dvel_dgs, dacc_dgs, vel, acc, jer); }

SMOOTH_END_NAMESPACE
