// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include "../cumulative_spline.hpp"

SMOOTH_BEGIN_NAMESPACE

template<int K, LieGroup G>
  requires(K > 0)
G cspline_eval_vs(
  std::ranges::sized_range auto && vs, const MatrixType auto & Bcum, Scalar<G> u, CSplineOutputs<G, K> out) noexcept
{
  assert(std::ranges::size(vs) == K);
  assert(Bcum.cols() == K + 1 && Bcum.rows() == K + 1);

  auto & [vel, acc, jer, dg, dv, da] = out;
  const auto n                       = dof(*std::ranges::begin(vs));
  // The acceleration recurrence needs velocity derivatives even if the
  // caller doesn't request them. Keep this workspace local to the product.
  SplineJacobian<G, K - 1> scratch;
  if constexpr (!IsCommutative<G>) {
    if (da && !dv) {
      scratch.resize(n, K * n);
      dv = scratch;
    }
  }
  G product           = Identity<G>(n);
  const auto width    = Eigen::fix<Dof<G>>(static_cast<int>(n));
  const bool need_acc = acc || jer || da;
  const bool need_vel = vel || need_acc || dv;
  const int order     = jer ? 3 : need_acc ? 2 : need_vel ? 1 : 0;
  Eigen::Matrix<Scalar<G>, K + 1, 4> U;
  for (int i = 0; i <= order; ++i) {
    const auto row = monomial_derivative<K>(u, static_cast<std::size_t>(i));
    U.col(i)       = Eigen::Map<const Eigen::Vector<Scalar<G>, K + 1>>(row[0].data());
  }

  Tangent<G> v, a;
  if (need_vel) { v.setZero(n); }
  if (need_acc) { a.setZero(n); }
  if (jer) { jer->setZero(); }

  if constexpr (IsCommutative<G>) {
    if (dg) { dg->setZero(); }
    if (dv) { dv->setZero(); }
    if (da) { da->setZero(); }
  }

  for (const auto & [i, vj] : std::views::enumerate(vs)) {
    const auto j        = i + 1;
    const auto offset   = i * n;
    const Scalar<G> B   = U.col(0).dot(Bcum.col(j));
    const Scalar<G> dB  = need_vel ? U.col(1).dot(Bcum.col(j)) : Scalar<G>(0);
    const Scalar<G> ddB = need_acc ? U.col(2).dot(Bcum.col(j)) : Scalar<G>(0);
    const Tangent<G> bv = B * vj;
    const G factor      = ::smooth::exp<G>(bv);
    product             = composition(product, factor);

    if constexpr (IsCommutative<G>) {
      if (dg) { dg->middleCols(offset, width).diagonal().setConstant(B); }
      if (dv) { dv->middleCols(offset, width).diagonal().setConstant(dB); }
      if (da) { da->middleCols(offset, width).diagonal().setConstant(ddB); }
      if (vel) { v += dB * vj; }
      if (acc) { a += ddB * vj; }
      if (jer) { *jer += U.col(3).dot(Bcum.col(j)) * vj; }
    } else {
      // Transport previous columns and time derivatives into the new frame.
      // In this frame the same right Jacobian D differentiates every transport.
      if (offset > 0 && (dg || need_vel)) {
        const auto A = Ad(inverse(factor));
        for (Eigen::Index k = 0; k < offset; k += n) {
          if (dg) { dg->middleCols(k, width).applyOnTheLeft(A); }
          if (dv) { dv->middleCols(k, width).applyOnTheLeft(A); }
          if (da) { da->middleCols(k, width).applyOnTheLeft(A); }
        }
        if (need_vel) { v.applyOnTheLeft(A); }
        if (need_acc) { a.applyOnTheLeft(A); }
        if (jer) { jer->applyOnTheLeft(A); }
      }

      if (dg || dv) {
        const TangentMap<G> D = B * dr_exp<G>(bv);
        if (dg) { dg->middleCols(offset, width) = D; }
        if (dv) {
          auto V      = dv->middleCols(offset, width);
          V.noalias() = ad<G>(v) * D;

          // Differentiate [v, vj] before adding dB*vj to v. Its bracket
          // with vj vanishes, so the diagonal update to V also comes last.
          if (da) {
            auto H      = da->middleCols(offset, width);
            H.noalias() = ad<G>(a) * D;
            H += dB * ad<G>(v);
            H.diagonal().array() += ddB;
            const TangentMap<G> bracket = dB * ad<G>(vj);
            for (Eigen::Index k = 0; k <= offset; k += n) {
              da->middleCols(k, width).noalias() -= bracket * dv->middleCols(k, width);
            }
          }
          V.diagonal().array() += dB;
        }
      }
      if (need_vel) { v += dB * vj; }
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
  return product;
}

template<int K, std::ranges::sized_range R, LieGroup G>
  requires(K > 0)
G cspline_eval_gs(R && gs, const MatrixType auto & Bcum, Scalar<G> u, CSplineOutputs<G, K + 1> out) noexcept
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

  // Store increment Jacobians in the last K blocks of the requested outputs.
  // The chain rule below converts them to knot Jacobians in place.
  const auto n     = dof(first);
  const auto width = Eigen::fix<Dof<G>>(static_cast<int>(n));
  CSplineOutputs<G, K> inc{.vel = out.vel, .acc = out.acc, .jer = out.jer};
  if (out.dg) { inc.dg = out.dg->rightCols(K * n); }
  if (out.dvel) { inc.dvel = out.dvel->rightCols(K * n); }
  if (out.dacc) { inc.dacc = out.dacc->rightCols(K * n); }
  const G product = cspline_eval_vs<K, G>(vs, Bcum, u, inc);

  if (out.dg || out.dvel || out.dacc) {
    if (out.dg) { out.dg->leftCols(width) = Ad(inverse(product)); }
    if (out.dvel) { out.dvel->leftCols(width).setZero(); }
    if (out.dacc) { out.dacc->leftCols(width).setZero(); }

    Eigen::Index offset = 0;
    for (const auto & vj : vs) {
      const TangentMap<G> right = dr_expinv<G>(vj);
      const TangentMap<G> left  = right - ad<G>(vj);
      const auto chain          = [&](auto & J) {
        if (!J) { return; }
        auto block = J->middleCols(offset + n, width);
        J->middleCols(offset, width).noalias() -= block * left;
        block.applyOnTheRight(right);
      };
      chain(out.dg);
      chain(out.dvel);
      chain(out.dacc);
      offset += n;
    }
  }
  return composition(first, product);
}

SMOOTH_END_NAMESPACE
