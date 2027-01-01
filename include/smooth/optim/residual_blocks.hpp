// Copyright (C) 2027 Petter Nilsson. MIT License.

#pragma once

#include <array>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "smooth/detail/utils.hpp"
#include "smooth/diff.hpp"
#include "smooth/optim/block.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace detail {

template<class F, std::size_t... I>
struct ResidualBlock
{
  F function;
  static constexpr std::array<std::size_t, sizeof...(I)> indices{I...};

  static auto arguments(const auto & x) { return wrt(std::get<I>(x)...); }
};

template<class... Blocks>
struct ResidualBlocks
{
  std::tuple<Blocks...> blocks;
};

template<class T>
inline constexpr bool is_residual_blocks = false;

template<class... Blocks>
inline constexpr bool is_residual_blocks<ResidualBlocks<Blocks...>> = true;

// Borrow only the functors for this solve. Both calls select from the state supplied by BlockModel.
template<diff::Type D, class Problem>
struct ResidualObjective
{
  Problem & problem;
  std::vector<Eigen::Index> columns{};
  Eigen::Index rows = 0;

  static auto vector(double r) { return Eigen::Vector<double, 1>(r); }
  template<class R>
  static const R & vector(const Eigen::MatrixBase<R> & r)
  { return r.derived(); }

  void linearize(BlockAccumulator & out, const auto &... args)
  {
    const auto x       = wrt(args...);
    const auto offsets = utils::array_psum(std::array{dof(args)...});
    auto add           = [&](auto & block) {
      const auto local    = block.arguments(x);
      const auto & [r, J] = diff::dr<1, D>(block.function, local);
      columns.clear();
      for (auto i : block.indices) {
        for (auto j = offsets[i]; j < offsets[i + 1]; ++j) { columns.push_back(j); }
      }
      out.add(vector(r), J, columns);
    };
    std::apply([&](auto &... block) { (add(block), ...); }, problem.blocks);
    rows = out.rows();
  }

  Eigen::VectorXd operator()(const auto &... args)
  {
    const auto x = wrt(args...);
    // Consume borrowed values before another block can reuse their storage.
    Eigen::VectorXd result(rows);
    Eigen::Index start = 0;
    auto append        = [&](const auto & value) {
      const auto & r = vector(value);
      const auto end = start + r.rows();
      if (end > result.size()) { result.conservativeResize(end); }
      result.segment(start, r.rows()) = r;
      start                           = end;
    };
    std::apply([&](auto &... block) { (append(std::apply(block.function, block.arguments(x))), ...); }, problem.blocks);
    if (start < result.size()) { result.conservativeResize(start); }
    return result;
  }
};

}  // namespace detail

/// Own a residual functor and select its arguments by zero-based index in wrt(...) order.
template<std::size_t... I, class F>
  requires(sizeof...(I) > 0)
auto on(F && f)
{ return detail::ResidualBlock<std::decay_t<F>, I...>{std::forward<F>(f)}; }

/// Combine local residuals for minimize. Each block is differentiated independently.
template<class... Blocks>
  requires(sizeof...(Blocks) > 0)
auto residual_blocks(Blocks &&... blocks)
{ return detail::ResidualBlocks<std::decay_t<Blocks>...>{{std::forward<Blocks>(blocks)...}}; }

SMOOTH_END_NAMESPACE
