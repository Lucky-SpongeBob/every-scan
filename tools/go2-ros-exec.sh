#!/usr/bin/env bash
# Run a command in the shared ROS 2 environment used by SCAN-Planner on Go2.
set -Ee

source /opt/ros/foxy/setup.bash
source /unitree/module/graph_pid_ws/install/local_setup.bash
source /home/unitree/fastlio_ws/install/local_setup.bash
source /home/unitree/autonomy_stack_go2/install/local_setup.bash
source /home/unitree/SCAN-Planner/install/local_setup.bash

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export ROS_LOCALHOST_ONLY=0
export CYCLONEDDS_URI="file://${SCAN_REMOTE_DDS_CONFIG:-/home/unitree/.config/ros2/cyclonedds.xml}"
export LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

unset SCAN_VLM_ENABLE SCAN_PROFOCUS SCAN_JEV_NAVIGATION

if (($# == 0)); then
  printf 'usage: %s <command> [args...]\n' "$0" >&2
  exit 2
fi

exec "$@"
