// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

/**
 * @file odeint.cpp ODE numerical integration example.
 */

#include <boost/numeric/odeint.hpp>
#include <functional>

#include "smooth/bundle.hpp"
#include "smooth/compat/odeint.hpp"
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
 */
int main(int, char const **)
{
  using state_t = smooth::Bundle<smooth::SO3d, smooth::SO3d>;
  using deriv_t = typename state_t::Tangent;

  std::srand(2);

  // equilibrium point
  const smooth::SO3d Xc = smooth::SO3d::Identity();

  const smooth::SO3d X1         = smooth::SO3d::Random();
  const smooth::SO3d X2         = smooth::SO3d::Random();
  const smooth::SO3d::Tangent d = 0.1 * smooth::SO3d::Tangent::Random();

  auto ode = [&](const state_t & state, deriv_t & deriv, double) {
    deriv.head<3>() = 0.1 * (state.part<0>() - Xc);
    deriv.tail<3>() = 0.1 * (state.part<1>() - Xc);
  };

  auto stepper = boost::numeric::odeint::
    runge_kutta4<state_t, double, deriv_t, double, boost::numeric::odeint::vector_space_algebra>();

  std::vector<double> tvec;
  std::vector<Eigen::Vector3d> v1, v2;

  state_t state1(X1, X1 + d), state2(X2, X2 + d);

  boost::numeric::odeint::integrate_const(std::ref(stepper), ode, state1, 0., 10., 0.01, [&](const state_t & s, double t) {
    tvec.push_back(t);
    v1.push_back(s.part<1>() - s.part<0>());
  });

  boost::numeric::odeint::integrate_const(
    std::ref(stepper), ode, state2, 0., 10., 0.01, [&](const state_t & s, double) { v2.push_back(s.part<1>() - s.part<0>()); });

#ifdef ENABLE_PLOTTING
  constexpr auto to_vector = std::ranges::to<std::vector>();
  matplot::figure();
  matplot::hold(matplot::on);
  plot(tvec, v1 | transform([](const auto & s) { return s(0); }) | to_vector, "r")->line_width(2);
  plot(tvec, v2 | transform([](const auto & s) { return s(0); }) | to_vector, ":r")->line_width(2);
  plot(tvec, v1 | transform([](const auto & s) { return s(1); }) | to_vector, "g")->line_width(2);
  plot(tvec, v2 | transform([](const auto & s) { return s(1); }) | to_vector, ":g")->line_width(2);
  plot(tvec, v1 | transform([](const auto & s) { return s(2); }) | to_vector, "b")->line_width(2);
  plot(tvec, v2 | transform([](const auto & s) { return s(2); }) | to_vector, ":b")->line_width(2);
  matplot::title("Difference");

  matplot::show();
#endif

  return 0;
}
