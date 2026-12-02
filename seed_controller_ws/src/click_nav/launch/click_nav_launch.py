"""
Click-to-drive: OptiTrack pose -> diff drive controller -> Sabertooth motors, with a map GUI.

Real robot (OptiTrack driver must be running and activated on the server):
    ros2 launch click_nav click_nav_launch.py

Simulation (no OptiTrack, motors untouched):
    ros2 launch click_nav click_nav_launch.py sim:=true

Separate from opti_waypoint_nav; do not run its launch.py at the same time
(its path_follower_node also drives the motors).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# ---- Edit tuning values here (with --symlink-install, no rebuild needed) ----
CONTROLLER_PARAMS = {
    'linear_kp': 3.0, 'linear_ki': 0.0, 'linear_kd': 0.25,
    'angular_kp': 4.0, 'angular_ki': 0.0, 'angular_kd': 0.25,
    'max_linear': 0.30,          # m/s
    'max_angular': 2.1,          # rad/s
    'goal_tolerance': 0.10,      # m
    'pivot_threshold_deg': 30.0,
}
MOTOR_PARAMS = {
    'half_track_width': 0.178,   # m
    'speed_to_mps': 0.01,        # m/s per Sabertooth unit
    'max_actuator': 50.0,
    'min_actuator': 15.0,        # raise if the robot stalls on small commands
}
MOCAP_PARAMS = {
    'rigid_body_name': '1',
    'yaw_offset_deg': -90.0,
}
GUI_PARAMS = {
    'x_min': -2.5, 'x_max': 2.5,
    'y_min': -1.75, 'y_max': 1.75,
}


def generate_launch_description():
    sim = LaunchConfiguration('sim')

    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='false',
                              description='true = simulated robot, no OptiTrack or motors'),

        # Real robot
        Node(package='click_nav', executable='mocap_pose_node',
             name='mocap_pose_node', output='screen', parameters=[MOCAP_PARAMS],
             condition=UnlessCondition(sim)),
        Node(package='click_nav', executable='diff_drive_motors',
             name='diff_drive_motors', output='screen', parameters=[MOTOR_PARAMS],
             condition=UnlessCondition(sim)),

        # Simulation
        Node(package='click_nav', executable='diff_drive_sim',
             name='differential_solver', output='screen',
             condition=IfCondition(sim)),

        # Both
        Node(package='click_nav', executable='diff_drive_controller',
             name='differential_controller', output='screen', parameters=[CONTROLLER_PARAMS]),
        Node(package='click_nav', executable='click_nav_gui',
             name='click_nav_gui', output='screen', parameters=[GUI_PARAMS]),
    ])