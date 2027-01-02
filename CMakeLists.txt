cmake_minimum_required(VERSION 3.15)
project(smooth VERSION 1.1.0)

include(GNUInstallDirs)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND DEFINED BUILD_EXAMPLES AND NOT DEFINED SMOOTH_BUILD_EXAMPLES)
  set(SMOOTH_BUILD_EXAMPLES "${BUILD_EXAMPLES}")
endif()
option(SMOOTH_BUILD_EXAMPLES "Build the examples." OFF)
message(STATUS "SMOOTH_BUILD_EXAMPLES set to: ${SMOOTH_BUILD_EXAMPLES}")

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND DEFINED BUILD_TESTS AND NOT DEFINED SMOOTH_BUILD_TESTS)
  set(SMOOTH_BUILD_TESTS "${BUILD_TESTS}")
endif()
option(SMOOTH_BUILD_TESTS "Build the tests." OFF)
message(STATUS "SMOOTH_BUILD_TESTS set to: ${SMOOTH_BUILD_TESTS}")

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND DEFINED BUILD_BENCHMARKS AND NOT DEFINED SMOOTH_BUILD_BENCHMARKS)
  set(SMOOTH_BUILD_BENCHMARKS "${BUILD_BENCHMARKS}")
endif()
option(SMOOTH_BUILD_BENCHMARKS "Build the performance benchmarks." OFF)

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
target_compile_features(smooth INTERFACE cxx_std_20)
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
if(SMOOTH_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(SMOOTH_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(SMOOTH_BUILD_BENCHMARKS)
  add_executable(smooth_benchmarks benchmarks/main.cpp benchmarks/optim.cpp)
  target_link_libraries(smooth_benchmarks PRIVATE smooth::smooth)
endif()
