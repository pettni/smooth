// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <ranges>
#include <utility>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace utils {
////////////////////////////
// INTERVAL BINARY SEARCH //
////////////////////////////

/**
 * @brief Find interval in sorted range with binary search.
 *
 * 1. If r is empty, returns r.end()                  (not found)
 * 2. If t < r.front(), returns r.end()               (not found)
 * 3. If t >= r.back(), returns r.end() - 1           (no upper bound)
 * 4. Otherwise returns it s.t. *it <= t < *(it + 1)
 *
 * @param r sorted range to search in
 * @param t value to search for
 * @param wo comparison operation with signature \p std::weak_ordering(const
 * std::ranges::range_value_t<_R> &, const _T &)
 *
 * @return range iterator it according to the above rules
 */
constexpr auto binary_interval_search(std::ranges::random_access_range auto && r, auto && t, auto && wo) noexcept
{
  const auto first = std::ranges::cbegin(r);
  const auto last  = std::ranges::cend(r);
  const auto upper = std::upper_bound(first, last, t, [&](const auto & value, const auto & element) {
    return wo(element, value) > 0;
  });
  return upper == first ? last : upper - 1;
}

/**
 * @brief Find interval in sorted range with binary search using default comparison.
 */
constexpr auto binary_interval_search(std::ranges::random_access_range auto && r, auto && t) noexcept
{
  return binary_interval_search(
    std::forward<decltype(r)>(r), std::forward<decltype(t)>(t), [](const auto & _s, const auto & _t) {
      return _s <=> _t;
    });
}

/////////////////////
// STATIC FOR LOOP //
/////////////////////

/**
 * @brief Compile-time for loop equivalent to the statement (f(0), f(1), ..., f(_I-1))
 */
template<std::size_t _I>
constexpr auto static_for(auto && f) noexcept(noexcept(std::invoke(f, std::integral_constant<std::size_t, 0>())))
{
  const auto f_caller = [&]<std::size_t... _Idx>(std::index_sequence<_Idx...>) {
    return (std::invoke(f, std::integral_constant<std::size_t, _Idx>()), ...);
  };

  return f_caller(std::make_index_sequence<_I>{});
}

/////////////////
// ARRAY UTILS //
/////////////////

/**
 * @brief Prefix-sum an array starting at zero
 */
template<typename _T, std::size_t _L>
constexpr std::array<_T, _L + 1> array_psum(const std::array<_T, _L> & x) noexcept
{
  std::array<_T, _L + 1> ret;
  ret[0] = _T(0);
  std::partial_sum(x.begin(), x.end(), std::next(ret.begin(), 1));
  return ret;
}

// Keep the existing adaptor names for users of smooth::utils.
using std::views::zip;
namespace views {
using std::views::pairwise_transform;
}

}  // namespace utils

SMOOTH_END_NAMESPACE
