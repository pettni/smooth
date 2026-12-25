// Copyright (C) 2021-2022 Petter Nilsson. MIT License.

#pragma once

#include <algorithm>
#include <utility>

#include "smooth/diff.hpp"
#include "wrt_impl.hpp"

SMOOTH_BEGIN_NAMESPACE

namespace diff {

namespace detail {

// Restore the exact value, including when evaluation throws. A view needs an owning snapshot.
template<typename T, typename Value>
struct RestoreValue
{
  T & target;
  Value original;
  ~RestoreValue() { target = std::move(original); }
};

template<typename W, typename S>
auto with_perturbation(W & w, Eigen::Index j, S step, auto && evaluate)
{
  if constexpr (RnType<W>) {
    // A Euclidean perturbation changes one coefficient, even for dynamic vectors.
    RestoreValue<typename W::Scalar, typename W::Scalar> restore{w[j], w[j]};
    w[j] += step;
    return evaluate();
  } else {
    RestoreValue<W, PlainObject<W>> restore{w, PlainObject<W>(w)};
    w = rplus<W>(w, step * Eigen::Vector<S, Dof<W>>::Unit(dof(w), j));
    return evaluate();
  }
}

template<std::size_t K = 1>
  requires(K >= 1 && K <= 2)
auto dr_numerical(auto && f, auto && x)
{
  using Wrt    = decltype(x);
  using Result = decltype(std::apply(f, x));
  using Scalar = ::smooth::Scalar<Result>;

  static constexpr auto NumArgs = std::tuple_size_v<std::decay_t<Wrt>>;

  static_assert(Manifold<Result>, "f(x) is not a Manifold");

  const Scalar eps = std::sqrt(Eigen::NumTraits<Scalar>::epsilon());

  // arguments are modified below, so we create a copy of those that come in as const
  auto x_nc   = wrt_copy_if_const(std::forward<Wrt>(x));
  Result fval = std::apply(f, x_nc);

  // static sizes
  static constexpr auto Nx = wrt_Dof<Wrt>();
  static constexpr auto Ny = Dof<Result>;

  // dynamic sizes
  const auto nx = std::apply([](auto &&... args) { return (dof(args) + ...); }, x_nc);
  const auto ny = dof<Result>(fval);

  // output variable
  Eigen::Matrix<Scalar, Ny, Nx> J(ny, nx);

  if constexpr (K == 1) {
    Eigen::Index I0 = 0;
    utils::static_for<NumArgs>([&](auto i) {
      auto & w = std::get<i>(x_nc);
      using W  = std::decay_t<decltype(w)>;

      const auto nx_j = dof<W>(w);

      for (auto j = 0; j != nx_j; ++j) {
        Scalar eps_j = eps;
        if constexpr (std::is_base_of_v<Eigen::MatrixBase<W>, W>) {
          // scale step size if we are in Rn
          eps_j *= abs(w[j]);
          if (eps_j == Scalar(0.)) { eps_j = eps; }
        }
        with_perturbation(w, j, eps_j, [&] {
          J.col(I0 + j) = rminus<Result>(std::apply(f, x_nc), fval) / eps_j;
        });
      }
      I0 += nx_j;
    });

    return std::make_pair(std::move(fval), std::move(J));
  }

  if constexpr (K == 2) {
    const auto sqrteps = std::sqrt(eps);
    Eigen::Matrix<Scalar, Nx, std::min(Nx, Ny) == -1 ? -1 : Nx * Ny> H(nx, nx * ny);

    // Fix the step sizes at the original point before applying any perturbations.
    Eigen::Vector<Scalar, Nx> steps(nx);
    steps.setConstant(sqrteps);
    Eigen::Index offset = 0;
    utils::static_for<NumArgs>([&](auto i) {
      const auto & w = std::get<i>(x_nc);
      if constexpr (RnType<std::decay_t<decltype(w)>>) {
        for (Eigen::Index j = 0; j < dof(w); ++j) {
          const Scalar step = sqrteps * abs(w[j]);
          if (step != 0) { steps(offset + j) = step; }
        }
      }
      offset += dof(w);
    });

    // Evaluate each single perturbation once. Keep unscaled differences in J and H
    // until all columns of J are available for the second difference.
    Eigen::Index col = 0;
    utils::static_for<NumArgs>([&](auto i1) {
      auto & w1 = std::get<i1>(x_nc);
      for (Eigen::Index k1 = 0; k1 < dof(w1); ++k1, ++col) {
        with_perturbation(w1, k1, steps(col), [&] {
          const Result F01 = std::apply(f, x_nc);
          J.col(col)       = rminus(F01, fval);

          // Preserve the perturbation order on non-commutative groups.
          Eigen::Index row = 0;
          utils::static_for<NumArgs>([&](auto i0) {
            auto & w0 = std::get<i0>(x_nc);
            for (Eigen::Index k0 = 0; k0 < dof(w0); ++k0, ++row) {
              with_perturbation(w0, k0, steps(row), [&] {
                const auto delta = rminus<Result>(std::apply(f, x_nc), F01);
                for (Eigen::Index j = 0; j < ny; ++j) { H(row, j * nx + col) = delta(j); }
              });
            }
          });
        });
      }
    });

    for (Eigen::Index j = 0; j < ny; ++j) {
      for (Eigen::Index k = 0; k < nx; ++k) {
        auto column = H.col(j * nx + k);
        column = (column - J.row(j).transpose()).cwiseQuotient(steps) / steps(k);
      }
    }
    J.array().rowwise() /= steps.transpose().array();

    return std::make_tuple(std::move(fval), std::move(J), std::move(H));
  }
}

// Internal objectives can share work between the value and Jacobian evaluations.
struct LinearizeTag
{};

/// @brief Callable types that provide first-order derivative
template<class F, class Wrt>
concept diffable_order1 = requires(F && f, Wrt && wrt) {
  std::apply(f, wrt);
  std::apply(std::bind_front(std::mem_fn(&std::decay_t<decltype(f)>::jacobian), f), wrt);
};  // NOLINT

/// @brief Callable types that provide second-order derivative
template<class F, class Wrt>
concept diffable_order2 = diffable_order1<F, Wrt> && requires(F && f, Wrt && wrt) {
  std::apply(std::bind_front(std::mem_fn(&std::decay_t<decltype(f)>::hessian), f), wrt);
};  // NOLINT

}  // namespace detail

template<std::size_t K, Type D>
auto dr(auto && f, auto && x)
{
  using F   = decltype(f);
  using Wrt = decltype(x);

  if constexpr (K == 0u) {
    // Only function value needed

    return std::make_tuple(std::apply(f, x));

  } else if constexpr (D == Type::Numerical) {
    // Numerical

    return detail::dr_numerical<K>(std::forward<F>(f), std::forward<Wrt>(x));

  } else if constexpr (D == Type::Autodiff) {
    // Autodiff

#ifdef SMOOTH_DIFF_AUTODIFF
    return dr_autodiff<K>(std::forward<F>(f), std::forward<Wrt>(x));
#else
    static_assert(D != Type::Autodiff, "compat/autodiff.hpp must be included before diff.hpp");
#endif

  } else if constexpr (D == Type::Ceres) {
    // Ceres

#ifdef SMOOTH_DIFF_CERES
    static_assert(K == 1, "Only K = 1 supported with Ceres");
    return dr_ceres(std::forward<F>(f), std::forward<Wrt>(x));
#else
    static_assert(D != Type::Ceres, "compat/ceres.hpp header must be included before diff.hpp");
#endif

  } else if constexpr (D == Type::Analytic) {
    // Analytic

    if constexpr (K == 1 && requires { linearize(detail::LinearizeTag{}, f, x); }) {
      return linearize(detail::LinearizeTag{}, f, x);
    } else if constexpr (K == 1) {
      return std::make_tuple(
        std::apply(f, x),
        std::apply(
          [&f](auto &&... args) -> decltype(auto) { return f.jacobian(std::forward<decltype(args)>(args)...); }, x));
    } else if constexpr (K == 2) {
      return std::make_tuple(
        std::apply(f, x),
        std::apply(
          [&f](auto &&... args) -> decltype(auto) { return f.jacobian(std::forward<decltype(args)>(args)...); }, x),
        std::apply(
          [&f](auto &&... args) -> decltype(auto) { return f.hessian(std::forward<decltype(args)>(args)...); }, x));
    }

  } else if constexpr (D == Type::Default) {
    // Default

    // If analytical derivatives exist
    if constexpr (K == 1 && detail::diffable_order1<F, Wrt>) {
      return dr<K, Type::Analytic>(std::forward<F>(f), std::forward<Wrt>(x));
    } else if constexpr (K == 2 && detail::diffable_order2<F, Wrt>) {
      return dr<K, Type::Analytic>(std::forward<F>(f), std::forward<Wrt>(x));
    } else {
      // Use best available method
      static constexpr Type DefaultType =
#ifdef SMOOTH_DIFF_AUTODIFF
        Type::Autodiff;
#elif defined SMOOTH_DIFF_CERES
        Type::Ceres;
#else
        Type::Numerical;
#endif
      return dr<K, DefaultType>(std::forward<F>(f), std::forward<Wrt>(x));
    }
  }
}

template<std::size_t K, Type D, std::size_t... Idx>
auto dr(auto && f, auto && x, std::index_sequence<Idx...>)
{
  // function taking reduced argument
  auto f_wrapped = [f = std::forward<decltype(f)>(f), &x](auto &&... arg_red) {
    // cast x to scalar type of arg_red
    using ArgScalar = std::common_type_t<Scalar<std::decay_t<decltype(arg_red)>>...>;
    auto arg_full   = smooth::wrt_cast<ArgScalar>(x);

    // copy in arg_red to correct positions in x
    ((std::get<Idx>(arg_full) = arg_red), ...);

    return std::apply(f, arg_full);
  };

  auto x_red = std::forward_as_tuple(std::get<Idx>(x)...);
  return dr<K, D>(std::move(f_wrapped), std::move(x_red));
}

template<std::size_t K>
auto dr(auto && f, auto && x)
{
  return dr<K, Type::Default>(std::forward<decltype(f)>(f), std::forward<decltype(x)>(x));
}

template<std::size_t K, std::size_t... Idx>
auto dr(auto && f, auto && x, std::index_sequence<Idx...> idx)
{
  return dr<K, Type::Default>(std::forward<decltype(f)>(f), std::forward<decltype(x)>(x), idx);
}

}  // namespace diff

SMOOTH_END_NAMESPACE
