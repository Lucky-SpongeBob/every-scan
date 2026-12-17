#include <gtest/gtest.h>

#include <path_searching/dyn_a_star.h>
#include <plan_env/grid_map.h>
#include <rclcpp/rclcpp.hpp>

namespace
{
template <typename T>
void setParameter(
    const rclcpp::Node::SharedPtr &node,
    const std::string &name,
    const T &value)
{
  if (!node->has_parameter(name))
    node->declare_parameter<T>(name, value);
  node->set_parameter(rclcpp::Parameter(name, value));
}
}  // namespace

TEST(DynamicAStar, ClearanceCostGuidesPathTowardCorridorCenter)
{
  rclcpp::init(0, nullptr);
  auto node = std::make_shared<rclcpp::Node>("test_dynamic_a_star");
  setParameter(node, "grid_map.resolution", 0.1);
  setParameter(node, "grid_map.sliding_map_size_x", 8.0);
  setParameter(node, "grid_map.sliding_map_size_y", 8.0);
  setParameter(node, "grid_map.sliding_map_size_z", 4.0);
  setParameter(node, "grid_map.local_update_range_x", 4.0);
  setParameter(node, "grid_map.local_update_range_y", 4.0);
  setParameter(node, "grid_map.local_update_range_z", 2.0);
  setParameter(node, "grid_map.obstacles_inflation_z_up", 0.3);
  setParameter(node, "grid_map.obstacles_inflation_z_down", 0.3);
  setParameter(node, "grid_map.double_cylinder_radius", 0.1);
  setParameter(node, "grid_map.double_cylinder_offset", 0.0);
  setParameter(node, "grid_map.map_sliding_en", false);
  setParameter(node, "grid_map.obstacle_decay_en", false);
  setParameter(node, "grid_map.p_hit", 0.85);
  setParameter(node, "grid_map.p_miss", 0.30);
  setParameter(node, "grid_map.p_min", 0.12);
  setParameter(node, "grid_map.p_max", 0.98);
  setParameter(node, "grid_map.p_occ", 0.80);
  setParameter(node, "grid_map.sensor_type", std::string("lidar"));

  auto grid_map = std::make_shared<GridMap>();
  grid_map->initMap(node.get());
  for (double y = -3.5; y <= 3.5; y += 0.05)
  {
    grid_map->setOccupancy(Eigen::Vector3d(-1.5, y, 0.1), 1.0);
    grid_map->setOccupancy(Eigen::Vector3d(1.5, y, 0.1), 1.0);
  }

  {
    AStar a_star;
    a_star.initGridMap(grid_map, Eigen::Vector3i(80, 80, 40));
    a_star.setGuidanceParameters(0.9, 4.0, 0.65, 1.5);
    const Eigen::Vector3d start(-0.8, -2.5, 0.1);
    const Eigen::Vector3d goal(-0.8, 2.5, 0.1);
    ASSERT_EQ(
        a_star.AstarSearch(0.1, start, goal),
        ASTAR_RET::SUCCESS);

    const auto path = a_star.getPath();
    ASSERT_GE(path.size(), 3u);
    double max_x = start.x();
    for (const auto &point : path)
    {
      max_x = std::max(max_x, point.x());
    }
    EXPECT_GT(max_x, -0.45);
    EXPECT_NEAR(path.front().x(), start.x(), 0.2);
    EXPECT_NEAR(path.back().x(), goal.x(), 0.2);
  }

  grid_map.reset();
  node.reset();
  rclcpp::shutdown();
}
