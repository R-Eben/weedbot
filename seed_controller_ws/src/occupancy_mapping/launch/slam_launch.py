"""
Occupancy-grid mapping with slam_toolbox, from the depth camera's virtual lidar (/scan).

Needs, also running:
    RealSense camera + Virtual Lidar   (publish /scan in camera_link)
    mocap_tf_node                      (publishes odom -> base_link from OptiTrack)

This launch publishes:
    base_link -> camera_link   static: where the camera sits on the robot
    map -> odom                slam_toolbox; the map is on /map (view in RViz, fixed frame 'map')

Camera offset (metres / radians, from base_link to camera_link). Set it from the command line:
    ros2 launch occupancy_mapping slam_launch.py camera_x:=0.15 camera_z:=0.20 camera_yaw:=0.0
or change the defaults in CAMERA_OFFSET below (with --symlink-install, no rebuild needed).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# ---- Default camera mount offset, base_link -> camera_link ----
CAMERA_OFFSET = {
    'camera_x': 0.0,       # m, forward
    'camera_y': 0.0,       # m, left
    'camera_z': 0.0,       # m, up
    'camera_roll': 0.0,    # rad
    'camera_pitch': 0.0,   # rad (positive tilts the camera down)
    'camera_yaw': 0.0,     # rad (positive turns the camera left)
}


def generate_launch_description():
    params_file = os.path.join(
        get_package_share_directory('occupancy_mapping'), 'config', 'slam_toolbox_params.yaml')

    args = [DeclareLaunchArgument(name, default_value=str(value),
                                  description='base_link -> camera_link offset')
            for name, value in CAMERA_OFFSET.items()]
    c = {name: LaunchConfiguration(name) for name in CAMERA_OFFSET}

    return LaunchDescription(args + [
        DeclareLaunchArgument('params_file', default_value=params_file,
                              description='slam_toolbox parameters'),

        # Foxy argument order: x y z yaw pitch roll parent child
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='camera_link_static_tf', output='screen',
             arguments=[c['camera_x'], c['camera_y'], c['camera_z'],
                        c['camera_yaw'], c['camera_pitch'], c['camera_roll'],
                        'base_link', 'camera_link']),

        Node(package='slam_toolbox', executable='async_slam_toolbox_node',
             name='slam_toolbox', output='screen',
             parameters=[LaunchConfiguration('params_file')]),
    ])
