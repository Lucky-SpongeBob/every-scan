cmake_minimum_required(VERSION 3.8)
project(lio_sc_pgo)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(GTSAM REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(message_filters REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters registration)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(visualization_msgs REQUIRED)

add_library(sc_pgo_core
  src/Scancontext.cpp)
target_include_directories(sc_pgo_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS})
ament_target_dependencies(sc_pgo_core Eigen3)
target_link_libraries(sc_pgo_core
  ${PCL_LIBRARIES})

add_executable(lio_sc_pgo_node
  src/pgo_node.cpp
  src/loop_consistency.cpp
  src/map_store.cpp
  src/pose_graph.cpp
  src/registration.cpp
  src/reporting.cpp
  src/scan_filter.cpp)
target_include_directories(lio_sc_pgo_node PRIVATE
  ${PCL_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR})
target_link_libraries(lio_sc_pgo_node
  sc_pgo_core
  gtsam
  ${PCL_LIBRARIES})
if(UNIX)
  # GTSAM depends on libmetis-gtsam from the same non-system prefix. DT_RPATH
  # is inherited by transitive libraries; RUNPATH is not.
  target_link_options(lio_sc_pgo_node PRIVATE "-Wl,--disable-new-dtags")
endif()
ament_target_dependencies(lio_sc_pgo_node
  geometry_msgs
  message_filters
  nav_msgs
  pcl_conversions
  rclcpp
  sensor_msgs
  std_msgs
  std_srvs
  visualization_msgs)

option(BUILD_TESTING "Build package tests" OFF)
if(BUILD_TESTING)
  enable_testing()
  add_executable(test_recovery test/recovery_test.cpp)
  target_include_directories(test_recovery PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GTSAM_INCLUDE_DIR})
  target_link_libraries(test_recovery gtsam)
  if(UNIX)
    target_link_options(test_recovery PRIVATE "-Wl,--disable-new-dtags")
  endif()
  add_test(NAME recovery COMMAND test_recovery)

  add_executable(test_loop_consistency
    test/loop_consistency_test.cpp
    src/loop_consistency.cpp)
  target_include_directories(test_loop_consistency PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${GTSAM_INCLUDE_DIR})
  target_link_libraries(test_loop_consistency gtsam)
  if(UNIX)
    target_link_options(test_loop_consistency PRIVATE "-Wl,--disable-new-dtags")
  endif()
  add_test(NAME loop_consistency COMMAND test_loop_consistency)

  add_executable(test_pose_graph_compaction
    test/pose_graph_compaction_test.cpp
    src/map_store.cpp
    src/pose_graph.cpp
    src/registration.cpp)
  target_include_directories(test_pose_graph_compaction PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIR})
  target_link_libraries(test_pose_graph_compaction
    sc_pgo_core
    gtsam
    ${PCL_LIBRARIES})
  if(UNIX)
    target_link_options(test_pose_graph_compaction PRIVATE "-Wl,--disable-new-dtags")
  endif()
  add_test(NAME pose_graph_compaction COMMAND test_pose_graph_compaction)

  add_executable(test_registration
    test/registration_test.cpp
    src/registration.cpp)
  target_include_directories(test_registration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIR})
  target_link_libraries(test_registration
    gtsam
    ${PCL_LIBRARIES})
  if(UNIX)
    target_link_options(test_registration PRIVATE "-Wl,--disable-new-dtags")
  endif()
  add_test(NAME registration COMMAND test_registration)

  add_executable(test_scan_filter
    test/scan_filter_test.cpp
    src/scan_filter.cpp)
  target_include_directories(test_scan_filter PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIR})
  target_link_libraries(test_scan_filter gtsam ${PCL_LIBRARIES})
  if(UNIX)
    target_link_options(test_scan_filter PRIVATE "-Wl,--disable-new-dtags")
  endif()
  add_test(NAME scan_filter COMMAND test_scan_filter)

  add_executable(test_map_store
    test/map_store_test.cpp
    src/map_store.cpp
    src/pose_graph.cpp
    src/registration.cpp)
  target_include_directories(test_map_store PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIR})
  target_link_libraries(test_map_store
    sc_pgo_core
    gtsam
    ${PCL_LIBRARIES})
  if(UNIX)
    target_link_options(test_map_store PRIVATE "-Wl,--disable-new-dtags")
  endif()
  add_test(NAME map_store COMMAND test_map_store)
endif()

install(TARGETS lio_sc_pgo_node
  DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch include
  DESTINATION share/${PROJECT_NAME})

ament_package()
