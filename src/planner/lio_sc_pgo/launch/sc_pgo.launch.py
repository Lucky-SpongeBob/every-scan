import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory("lio_sc_pgo"), "config", "sc_pgo.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("input_odom_topic", default_value="/Odometry"),
        DeclareLaunchArgument(
            "input_cloud_topic", default_value="/cloud_registered_body"),
        DeclareLaunchArgument(
            "input_health_topic", default_value="/fastlio/valid"),
        DeclareLaunchArgument("output_odom_topic", default_value="/LIO/pgo/odom"),
        DeclareLaunchArgument(
            "reset_epoch_topic", default_value="/LIO/pgo/pose_reset_epoch"),
        DeclareLaunchArgument(
            "health_topic", default_value="/LIO/pgo/health"),
        DeclareLaunchArgument("map_frame", default_value="camera_init"),
        DeclareLaunchArgument("output_child_frame", default_value="body"),
        Node(
            package="lio_sc_pgo",
            executable="lio_sc_pgo_node",
            name="lio_sc_pgo",
            output="screen",
            parameters=[
                config,
                {
                    "input_odom_topic": LaunchConfiguration("input_odom_topic"),
                    "input_cloud_topic": LaunchConfiguration("input_cloud_topic"),
                    "input_health_topic": LaunchConfiguration("input_health_topic"),
                    "output_odom_topic": LaunchConfiguration("output_odom_topic"),
                    "reset_epoch_topic": LaunchConfiguration("reset_epoch_topic"),
                    "health_topic": LaunchConfiguration("health_topic"),
                    "map_frame": LaunchConfiguration("map_frame"),
                    "output_child_frame": LaunchConfiguration("output_child_frame"),
                },
            ],
        ),
    ])
