cmake_minimum_required(VERSION 3.20)
project(smooth VERSION 2.0.0)

include(GNUInstallDirs)

option(BUILD_EXAMPLES "Build the examples." OFF)
message(STATUS "BUILD_EXAMPLES set to: ${BUILD_EXAMPLES}")

option(BUILD_TESTS "Build the tests." OFF)
message(STATUS "BUILD_TESTS set to: ${BUILD_TESTS}")

option(BUILD_BENCHMARKS "Build the performance benchmarks." OFF)

# ---------------------------------------------------------------------------------------
# INCLUDES
# ---------------------------------------------------------------------------------------
include(CMakePackageConfigHelpers)

# ---------------------------------------------------------------------------------------
# DEPENDENCIES
# ---------------------------------------------------------------------------------------
find_package(Eigen3 3.4 REQUIRED)

# ---------------------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------------------
configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/config/version.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/smooth/version.hpp @ONLY
)

# ---------------------------------------------------------------------------------------
# TARGETS
# ---------------------------------------------------------------------------------------
add_library(smooth INTERFACE)
add_library(smooth::smooth ALIAS smooth)
target_compile_features(smooth INTERFACE cxx_std_23)
target_include_directories(
  smooth
  INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(smooth INTERFACE Eigen3::Eigen)

# ---------------------------------------------------------------------------------------
# INSTALLATION
# ---------------------------------------------------------------------------------------

# Header files
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/smooth/version.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}
)

# Targets
install(
  TARGETS smooth
  EXPORT ${PROJECT_NAME}_targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

# ---------------------------------------------------------------------------------------
# CMAKE CONFIGURATION
# ---------------------------------------------------------------------------------------
set(export_dest_dir ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME})

# Generate TARGETS files
install(
  EXPORT ${PROJECT_NAME}_targets
  FILE ${PROJECT_NAME}Targets.cmake
  NAMESPACE ${PROJECT_NAME}::
  DESTINATION ${export_dest_dir}
)

# Generate CONFIG file
configure_package_config_file(
  cmake/ConfigTemplate.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  INSTALL_DESTINATION ${export_dest_dir}
  NO_SET_AND_CHECK_MACRO
)

# Generate VERSION file
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

# Install CONFIG and VERSION files
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
        DESTINATION ${export_dest_dir}
)

# ---------------------------------------------------------------------------------------
# EXECUTABLES
# ---------------------------------------------------------------------------------------
if(BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(BUILD_BENCHMARKS)
  add_executable(smooth_benchmarks benchmarks/main.cpp benchmarks/optim.cpp)
  target_link_libraries(smooth_benchmarks PRIVATE smooth::smooth)
endif()
