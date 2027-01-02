// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

/**
 * @file odeint.cpp ODE numerical integration example.
 */

#include "smooth/compat/odeint.hpp"

#include <boost/numeric/odeint.hpp>
#include <functional>

#include "smooth/bundle.hpp"
#include "smooth/so3.hpp"

#ifdef ENABLE_PLOTTING
#include <matplot/matplot.h>
#include <ranges>
#include <vector>

using matplot::plot;
using std::views::transform;
#endif

/**
 * @brief Numerically solve the following ODE on \f$ \mathbb{SO}(3) \times \mathbb{R}^3 \f$:
 *
 * \f[
 * \mathrm{d}^r X_t = v(t)  \\
 * \mathrm{d}^r v_t = -k_p * (X(t) \ominus X_{des}(t)) - k_d * v(t)
 * \f]
 */
int main(int, char const **)
{
  using state_t = smooth::Bundle<smooth::SO3d, Eigen::Vector3d>;
  using deriv_t = typename state_t::Tangent;

  std::srand(5);

  // equilibrium point
  const smooth::SO3d Xdes = smooth::SO3d::Identity();

  // "control" proportional and derivative gains
  constexpr double kp = 1;
  constexpr double kd = 1;

  auto ode = [&](const state_t & state, deriv_t & deriv, double) {
    deriv.template head<3>() = state.part<1>();
    deriv.template tail<3>() = -kp * (state.part<0>() - Xdes) - kd * state.part<1>();
  };

  state_t state;
  state.part<0>() = smooth::SO3d(Eigen::Quaterniond(0, 0.8, 0, 0.1));
  state.part<1>() = Eigen::Vector3d(0, 0, 2);

  std::vector<double> tvec;
  std::vector<state_t> gvec;

  auto stepper = boost::numeric::odeint::
    runge_kutta4<state_t, double, deriv_t, double, boost::numeric::odeint::vector_space_algebra>();

  boost::numeric::odeint::integrate_const(
    std::ref(stepper), ode, state, 0., 10., 0.01, [&tvec, &gvec](const state_t & s, double t) {
      tvec.push_back(t);
      gvec.push_back(s);
    });

#ifdef ENABLE_PLOTTING
  constexpr auto to_vector = std::ranges::to<std::vector>();
  matplot::figure();
  matplot::hold(matplot::on);
  // plot a sphere
  auto phi = matplot::linspace(0, 2 * M_PI, 200);
  for (double h = -0.9; h < 0.95; h += 0.2) {
    auto xsph = phi | transform([&](double p) { return std::sqrt(1. - h * h) * std::cos(p); }) | to_vector;
    auto ysph = phi | transform([&](double p) { return std::sqrt(1. - h * h) * std::sin(p); }) | to_vector;
    auto zsph = phi | transform([&](double) { return h; }) | to_vector;
    matplot::plot3(xsph, ysph, zsph)->line_width(0.25).color("gray");
    matplot::plot3(ysph, zsph, xsph)->line_width(0.25).color("gray");
    matplot::plot3(zsph, xsph, ysph)->line_width(0.25).color("gray");
  }
  // plot the trajectory
  auto xyz = gvec | transform([](const auto & s) { return s.template part<0>() * Eigen::Vector3d::UnitZ(); });
  matplot::plot3(
    xyz | transform([](const auto & s) { return s.x(); }) | to_vector,
    xyz | transform([](const auto & s) { return s.y(); }) | to_vector,
    xyz | transform([](const auto & s) { return s.z(); }) | to_vector)
    ->line_width(4)
    .color("blue");
  matplot::title("Attitude");

  matplot::figure();
  matplot::hold(matplot::on);
  plot(tvec, gvec | transform([](const auto & s) { return s.template part<1>()[0]; }) | to_vector, "r")->line_width(2);
  plot(tvec, gvec | transform([](const auto & s) { return s.template part<1>()[1]; }) | to_vector, "g")->line_width(2);
  plot(tvec, gvec | transform([](const auto & s) { return s.template part<1>()[2]; }) | to_vector, "b")->line_width(2);
  matplot::title("Velocity");

  matplot::show();
#endif

  return 0;
}
