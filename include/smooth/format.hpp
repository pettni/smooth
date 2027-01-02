// Copyright (C) 2027 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <format>
#include <string_view>

#include "se2.hpp"
#include "se3.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace detail {

// Parse the scalar specifier once and reuse it for every component.
template<class Scalar>
struct GroupFormatter : std::formatter<Scalar>
{
  auto write(std::format_context & ctx, const auto &... parts) const
  {
    (append(ctx, parts), ...);
    return ctx.out();
  }

private:
  void append(std::format_context & ctx, const Scalar & value) const
  { ctx.advance_to(std::formatter<Scalar>::format(value, ctx)); }

  void append(std::format_context & ctx, std::string_view text) const
  { ctx.advance_to(std::ranges::copy(text, ctx.out()).out); }
};

}  // namespace detail

SMOOTH_END_NAMESPACE

template<class Scalar>
struct std::formatter<smooth::SO2<Scalar>> : smooth::detail::GroupFormatter<Scalar>
{
  auto format(const smooth::SO2<Scalar> & g, std::format_context & ctx) const { return this->write(ctx, g.angle()); }
};

template<class Scalar>
struct std::formatter<smooth::SE2<Scalar>> : smooth::detail::GroupFormatter<Scalar>
{
  auto format(const smooth::SE2<Scalar> & g, std::format_context & ctx) const
  {
    const auto p = g.r2();
    return this->write(ctx, "r2: [", p.x(), ", ", p.y(), "], so2: ", g.so2().angle());
  }
};

template<class Scalar>
struct std::formatter<smooth::SO3<Scalar>> : smooth::detail::GroupFormatter<Scalar>
{
  auto format(const smooth::SO3<Scalar> & g, std::format_context & ctx) const
  {
    const auto q = g.quat();
    return this->write(ctx, "[", q.w(), ", ", q.x(), ", ", q.y(), ", ", q.z(), "]");
  }
};

template<class Scalar>
struct std::formatter<smooth::SE3<Scalar>> : smooth::detail::GroupFormatter<Scalar>
{
  auto format(const smooth::SE3<Scalar> & g, std::format_context & ctx) const
  {
    const auto p = g.r3();
    const auto q = g.so3().quat();
    return this->write(
      ctx, "r3: [", p.x(), ", ", p.y(), ", ", p.z(), "], so3: [", q.w(), ", ", q.x(), ", ", q.y(), ", ", q.z(), "]");
  }
};
