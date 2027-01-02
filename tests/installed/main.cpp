#include <smooth/format.hpp>
#include <smooth/optim.hpp>

int main()
{
  static_assert(SMOOTH_VERSION_GTE(2, 0, 0));
  return std::format("{}", smooth::SO3d::Identity()) == "[1, 0, 0, 0]" ? 0 : 1;
}
