#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

inline void check(bool ok, const char * message)
{
  if (!ok) { throw std::runtime_error(message); }
}

struct Benchmark
{
  std::string_view name;
  std::size_t calls;

  void measure(std::size_t batch, auto operation) const
  {
    auto repeat = [&](std::size_t count) {
      double sum = 0;
      for (std::size_t i = 0; i < count; ++i) { sum += operation(i); }
      check(std::isfinite(sum), "non-finite checksum");
      return sum;
    };

    // A fixed number of calls for external profilers, independent of timing.
    if (calls) {
      std::cout << name << " checksum " << repeat(calls) << '\n';
      return;
    }

    using Clock     = std::chrono::steady_clock;
    double checksum = repeat(batch);  // warm up
    std::array<double, 7> samples;
    for (double & ns : samples) {
      const auto start = Clock::now();
      checksum += repeat(batch);
      ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / static_cast<double>(batch);
    }
    std::sort(samples.begin(), samples.end());
    std::cout << name << "  " << samples[samples.size() / 2] << " ns/op  (" << batch << " ops/sample)  checksum "
              << checksum << '\n';
  }
};

void optim_dense(const Benchmark & bench);
void optim_sparse(const Benchmark & bench);
void optim_block(const Benchmark & bench);
