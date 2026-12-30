import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bridge_config = os.path.join(
        get_package_share_directory("lio_bridge"), "config", "fastlio_bridge.yaml")

    launch_defaults = {
        "output_frame_id": "world",
        "output_child_frame_id": "base",
        "odom_topic": "/Odometry",
        "input_health_topic": "",
        "input_pose_reset_topic": "/LIO/pgo/pose_reset_epoch",
        "output_health_topic": "/LIO/health",
        "output_pose_reset_topic": "/LIO/pose_reset_epoch",
        "drift_signal_topic": "/LIO/bridge/drift",
        "drift_magnitude_topic": "/LIO/bridge/drift_disagreement_m",
        "chassis_speed_topic": "/LIO/bridge/chassis_speed",
        "health_timeout_sec": "0.6",
        "max_pose_magnitude_m": "1000.0",
        "max_step_distance_m": "3.0",
        "max_step_speed_mps": "4.0",
        "velocity_window_sec": "1.0",
        "velocity_deadband": "0.12",
        "max_velocity": "2.0",
        "max_timestamp_gap_sec": "0.25",
        "sport_velocity_enabled": "true",
        "sport_velocity_topic": "/sportmodestate",
        "sport_velocity_max_age_sec": "0.30",
        "drift_leak_time_constant_sec": "6.0",
        "drift_confirm_distance_m": "0.35",
        "drift_max_update_gap_sec": "0.50",
        "drift_settle_after_reset_sec": "4.0",
        "secondary_cloud_enabled": "true",
        "secondary_cloud_topic": "/utlidar/cloud_base",
        "secondary_cloud_max_age": "0.12",
        "secondary_transform_x": "0.068127",
        "secondary_transform_y": "-0.025234",
        "secondary_transform_z": "-0.076623",
        "secondary_transform_roll_deg": "0.70759",
        "secondary_transform_pitch_deg": "-13.25043",
        "secondary_transform_yaw_deg": "-2.02099",
        "use_sim_time": "false",
    }
    launch_arguments = [
        DeclareLaunchArgument(name, default_value=default)
        for name, default in launch_defaults.items()
    ]
    launch_parameters = {
        name: LaunchConfiguration(name) for name in launch_defaults
    }

    return LaunchDescription([
        *launch_arguments,
        Node(
            package="lio_bridge",
            executable="lio_bridge_node",
            name="lio_bridge",
            output="screen",
            parameters=[
                bridge_config,
                {
                    **launch_parameters,
                    "cloud_topic": "/cloud_registered_body",
                    "output_vehicle_topic": "/LIO/odom_vehicle",
                    "output_imu_topic": "/LIO/odom_imu",
                    "output_cloud_topic": "/LIO/clouds_lidar",
                },
            ],
        ),
    ])
