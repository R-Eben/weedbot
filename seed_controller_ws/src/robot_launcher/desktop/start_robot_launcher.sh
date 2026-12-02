#!/usr/bin/env bash
# Sources ROS 2 and the workspace, then opens the robot launcher.
# Used by the desktop icon; also fine to run from a terminal.
source /opt/ros/foxy/setup.bash
source "$HOME/seed25/ros_packages/seed_controller_ws/install/setup.bash"
exec ros2 run robot_launcher launcher "$@"
