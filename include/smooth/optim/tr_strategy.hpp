// Copyright (C) 2023 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <concepts>
#include <type_traits>

#include "smooth/version.hpp"

SMOOTH_BEGIN_NAMESPACE

/// A solve copies the initial strategy and updates its trust radius after each trial.
template<class S>
concept TrustRegionStrategy = std::is_object_v<S> && std::copy_constructible<S> && requires(S & s, double rho) {
  { s.get_delta() } -> std::convertible_to<double>;
  { s.step_and_update(rho) } -> std::convertible_to<bool>;
};

/**
 * @brief Trust region strategy used in the Ceres solver.
 *
 * https://github.com/ceres-solver/ceres-solver/blob/master/internal/ceres/levenberg_marquardt_strategy.cc
 */
class CeresStrategy
{
public:
  inline double get_delta() const { return m_delta; }
  inline bool step_and_update(const double rho)
  {
    if (rho > 1e-3) {
      const double two_rho_min_1 = 2 * rho - 1;
      m_delta /= std::max(1. / 3, 1 - two_rho_min_1 * two_rho_min_1 * two_rho_min_1);
      m_reduce = 2;
      return true;
    } else {
      m_delta /= m_reduce;
      m_reduce *= 2;
      return false;
    }
  }

private:
  double m_delta{10000};
  double m_reduce{2};
};

/**
 * @brief Trust region strategy used in:
 *
 * Fast Nonlinear Least Squares Optimization of Large-Scale Semi-Sparse Problems
 */
class DisneyStrategy
{
public:
  inline double get_delta() const { return m_delta; }

  inline bool step_and_update(const double rho)
  {
    if (rho > 0) {
      m_delta = 1000;
      return true;
    } else {
      m_delta /= 10;
      return false;
    }
  }

private:
  double m_delta{1000};
};

SMOOTH_END_NAMESPACE
