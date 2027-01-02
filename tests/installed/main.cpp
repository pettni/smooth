#include <smooth/so3.hpp>

int main()
{
  return smooth::SO3d::Identity().dof() == 3 ? 0 : 1;
}
