import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bridge_config = os.path.join(
        get_package_share_directory("lio_bridge"), "config", "fastlio_bridge.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("output_frame_id", default_value="world"),
        DeclareLaunchArgument("output_child_frame_id", default_value="base"),
        DeclareLaunchArgument("velocity_window_sec", default_value="1.0"),
        DeclareLaunchArgument("velocity_deadband", default_value="0.12"),
        DeclareLaunchArgument("max_velocity", default_value="2.0"),
        DeclareLaunchArgument("max_timestamp_gap_sec", default_value="0.25"),
        DeclareLaunchArgument("secondary_cloud_enabled", default_value="true"),
        DeclareLaunchArgument("secondary_cloud_topic", default_value="/utlidar/cloud_base"),
        DeclareLaunchArgument("secondary_cloud_max_age", default_value="0.20"),
        DeclareLaunchArgument("secondary_transform_x", default_value="-0.192417"),
        DeclareLaunchArgument("secondary_transform_y", default_value="0.101337"),
        DeclareLaunchArgument("secondary_transform_z", default_value="-0.176890"),
        DeclareLaunchArgument("secondary_transform_yaw_deg", default_value="-2.02099"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(
            package="lio_bridge",
            executable="lio_bridge_node",
            name="lio_bridge",
            output="screen",
            parameters=[
                bridge_config,
                {
                    "odom_topic": "/Odometry",
                    "cloud_topic": "/cloud_registered_body",
                    "secondary_cloud_enabled": LaunchConfiguration(
                        "secondary_cloud_enabled"),
                    "secondary_cloud_topic": LaunchConfiguration(
                        "secondary_cloud_topic"),
                    "secondary_cloud_max_age": LaunchConfiguration(
                        "secondary_cloud_max_age"),
                    "secondary_transform_x": LaunchConfiguration(
                        "secondary_transform_x"),
                    "secondary_transform_y": LaunchConfiguration(
                        "secondary_transform_y"),
                    "secondary_transform_z": LaunchConfiguration(
                        "secondary_transform_z"),
                    "secondary_transform_yaw_deg": LaunchConfiguration(
                        "secondary_transform_yaw_deg"),
                    "output_vehicle_topic": "/LIO/odom_vehicle",
                    "output_imu_topic": "/LIO/odom_imu",
                    "output_cloud_topic": "/LIO/clouds_lidar",
                    "output_frame_id": LaunchConfiguration("output_frame_id"),
                    "output_child_frame_id": LaunchConfiguration("output_child_frame_id"),
                    "velocity_window_sec": LaunchConfiguration("velocity_window_sec"),
                    "velocity_deadband": LaunchConfiguration("velocity_deadband"),
                    "max_velocity": LaunchConfiguration("max_velocity"),
                    "max_timestamp_gap_sec": LaunchConfiguration("max_timestamp_gap_sec"),
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                },
            ],
        ),
    ])
