// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

/**
 * @file bspline.cpp B-spline example.
 */

#include "smooth/spline/bspline.hpp"

#include "smooth/so3.hpp"

#ifdef ENABLE_PLOTTING
#include <matplot/matplot.h>
#include <ranges>
#include <vector>

using matplot::plot;
using std::views::transform;
#endif

/**
 * @brief Define and plot a B-spline on \f$ \mathbb{SO}(3)\f$.
 */
int main(int, char const **)
{
  std::srand(5);

  double dt = 2;  // knot distance

  std::vector<smooth::SO3d> ctrl_pts;
  std::vector<double> tstamps;
  ctrl_pts.push_back(smooth::SO3d::Random());
  tstamps.push_back(0);

  for (auto i = 0u; i != 20; ++i) {
    ctrl_pts.push_back(ctrl_pts.back() + 0.3 * Eigen::Vector3d::Random());
    tstamps.push_back(tstamps.back() + dt);
  }

  // spline characteristics
  constexpr std::size_t K = 5;
  double t0               = tstamps.front() + dt * (K - 1) / 2;

  // create spline
  smooth::BSpline<K, smooth::SO3d> spline(t0, dt, ctrl_pts);

#ifdef ENABLE_PLOTTING
  constexpr auto to_vector = std::ranges::to<std::vector>();
  auto tvec = matplot::linspace(spline.t_min(), spline.t_max(), 300);
  std::vector<smooth::SO3d> gvec;
  std::vector<Eigen::Vector3d> vvec, avec;

  for (auto t : tvec) {
    Eigen::Vector3d vel, acc;
    auto g = spline(t, vel, acc);
    gvec.push_back(g);
    vvec.push_back(vel);
    avec.push_back(acc);
  }

  matplot::figure();
  matplot::hold(matplot::on);
  plot(tvec, gvec | transform([](const auto & s) { return s.quat().x(); }) | to_vector, "b")->line_width(2);
  plot(tvec, gvec | transform([](const auto & s) { return s.quat().y(); }) | to_vector, "r")->line_width(2);
  plot(tvec, gvec | transform([](const auto & s) { return s.quat().z(); }) | to_vector, "g")->line_width(2);
  plot(tvec, gvec | transform([](const auto & s) { return s.quat().w(); }) | to_vector, "b")->line_width(2);
  plot(tstamps, ctrl_pts | transform([](const auto & s) { return s.quat().x(); }) | to_vector, "ob");
  plot(tstamps, ctrl_pts | transform([](const auto & s) { return s.quat().y(); }) | to_vector, "or");
  plot(tstamps, ctrl_pts | transform([](const auto & s) { return s.quat().z(); }) | to_vector, "og");
  plot(tstamps, ctrl_pts | transform([](const auto & s) { return s.quat().w(); }) | to_vector, "ob");
  matplot::title("Angles");

  matplot::figure();
  matplot::hold(matplot::on);
  plot(tvec, vvec | transform([](const auto & s) { return s[0]; }) | to_vector, "r")->line_width(2);
  plot(tvec, vvec | transform([](const auto & s) { return s[1]; }) | to_vector, "g")->line_width(2);
  plot(tvec, vvec | transform([](const auto & s) { return s[2]; }) | to_vector, "b")->line_width(2);
  matplot::title("Velocity");

  matplot::figure();
  matplot::hold(matplot::on);
  plot(tvec, avec | transform([](const auto & s) { return s[0]; }) | to_vector, "r")->line_width(2);
  plot(tvec, avec | transform([](const auto & s) { return s[1]; }) | to_vector, "g")->line_width(2);
  plot(tvec, avec | transform([](const auto & s) { return s[2]; }) | to_vector, "b")->line_width(2);
  matplot::title("Acceleration");

  matplot::show();
#endif

  return 0;
}
