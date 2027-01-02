// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

/**
 * @file min_deriv.cpp Minimum derivative example.
 */

#include "smooth/detail/utils.hpp"
#include "smooth/so3.hpp"
#include "smooth/spline/fit.hpp"

#ifdef ENABLE_PLOTTING
#include <matplot/matplot.h>
#include <ranges>
#include <vector>
#endif

int main(int, char const **)
{
  using G = smooth::SO3d;

  std::vector<double> x{0, 1, 2.5, 3, 4, 5};
  std::vector<G> y{
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
    smooth::SO3d::Random(),
  };

  const auto c0   = smooth::fit_spline(x, y, smooth::spline_specs::PiecewiseConstant<G>{});
  const auto c1   = smooth::fit_spline(x, y, smooth::spline_specs::PiecewiseLinear<G>{});
  const auto c3_f = smooth::fit_spline(x, y, smooth::spline_specs::FixedDerCubic<G, 1>{});
  const auto c3_n = smooth::fit_spline(x, y, smooth::spline_specs::FixedDerCubic<G, 2>{});
  const auto c5   = smooth::fit_spline(x, y, smooth::spline_specs::MinDerivative<G, 6, 3, 4>{});
  const auto c6   = smooth::fit_spline(x, y, smooth::spline_specs::MinDerivative<G, 6, 4, 4>{});
  const auto b    = smooth::fit_bspline<5>(x, y, 0.5);

#ifdef ENABLE_PLOTTING
  constexpr auto to_vector = std::ranges::to<std::vector>();
  std::vector<double> tt = matplot::linspace(-1, 6, 500);

  matplot::figure();
  matplot::hold(matplot::on);
  const auto plot_spline = [&](const auto & spline) {
    auto values = tt | std::views::transform([&](double t) { return spline(t).quat().w(); });
    matplot::plot(tt, values | to_vector)->line_width(2);
  };
  plot_spline(c0);
  plot_spline(c1);
  plot_spline(c3_f);
  plot_spline(c3_n);
  plot_spline(c5);
  plot_spline(c6);
  plot_spline(b);
  matplot::plot(x, y | std::views::transform([](const auto & g) { return g.quat().w(); }) | to_vector, "x")->marker_size(20);
  matplot::title("Values");
  matplot::legend({"deg0", "deg1", "deg3_f", "deg3_n", "min_{jerk}", "min_{snap}", "bspline"});

  matplot::show();
#endif

  return 0;
}
