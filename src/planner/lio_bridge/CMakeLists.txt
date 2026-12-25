cmake_minimum_required(VERSION 3.8)
project(lio_bridge)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(unitree_go QUIET)

add_executable(lio_bridge_node
  src/lio_bridge_node.cpp
  src/bridge_core.cpp)
ament_target_dependencies(
  lio_bridge_node builtin_interfaces geometry_msgs nav_msgs rclcpp sensor_msgs std_msgs tf2 tf2_ros)
if(unitree_go_FOUND)
  ament_target_dependencies(lio_bridge_node unitree_go)
  target_compile_definitions(
    lio_bridge_node PRIVATE LIO_BRIDGE_HAS_UNITREE_GO=1)
endif()

option(BUILD_TESTING "Build package tests" OFF)
if(BUILD_TESTING)
  enable_testing()
  add_executable(test_bridge_core
    test/bridge_core_test.cpp
    src/bridge_core.cpp)
  target_include_directories(test_bridge_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
  ament_target_dependencies(
    test_bridge_core builtin_interfaces sensor_msgs tf2)
  add_test(NAME bridge_core COMMAND test_bridge_core)
  add_test(
    NAME bridge_configuration
    COMMAND ${CMAKE_COMMAND}
      -DFASTLIO_CONFIG=${CMAKE_CURRENT_SOURCE_DIR}/config/mid360_fastlio.yaml
      -DBRIDGE_CONFIG=${CMAKE_CURRENT_SOURCE_DIR}/config/fastlio_bridge.yaml
      -DFASTLIO_PATCH=${CMAKE_CURRENT_SOURCE_DIR}/../../../tools/patches/fast_lio_health_gate.patch
      -P ${CMAKE_CURRENT_SOURCE_DIR}/test/configuration_test.cmake)
endif()

install(TARGETS lio_bridge_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
