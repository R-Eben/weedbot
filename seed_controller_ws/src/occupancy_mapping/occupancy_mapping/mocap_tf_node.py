#!/usr/bin/env python3
"""
mocap_tf_node.py

Broadcasts the robot's OptiTrack pose as a TF transform, so SLAM / RViz can
place the robot (and everything attached to base_link) in the world.

Subscribes:
    /rigid_bodies               mocap4r2_msgs/RigidBodies
Broadcasts (TF):
    odom_frame -> base_frame    (default odom -> base_link), planar: x, y, yaw only

TF tree with slam_launch.py running:
    map -> odom            slam_toolbox
    odom -> base_link      this node (OptiTrack)
    base_link -> camera_link   static, from slam_launch.py
    camera_link -> ...         realsense driver

Parameters:
    rigid_body_name  (str,   default '1')        name of the robot's rigid body in Motive
    yaw_offset_deg   (float, default -90.0)      rotation applied to the mocap orientation so
                                                 yaw=0 points along the robot's front
                                                 (same convention as click_nav's mocap_pose_node)
    odom_frame       (str,   default 'odom')
    base_frame       (str,   default 'base_link')
    use_local_time   (bool,  default True)       stamp with this machine's clock instead of
                                                 the mocap server's (avoids TF errors when
                                                 the two clocks are not synchronized)
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TransformStamped
from mocap4r2_msgs.msg import RigidBodies
from scipy.spatial.transform import Rotation as R
from tf2_ros import TransformBroadcaster


class MocapTfNode(Node):
    def __init__(self):
        super().__init__('mocap_tf_node')

        self.declare_parameter('rigid_body_name', '1')
        self.declare_parameter('yaw_offset_deg', -90.0)
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('use_local_time', True)

        self.body_name_ = str(self.get_parameter('rigid_body_name').value)
        self.correction_ = R.from_euler(
            'z', self.get_parameter('yaw_offset_deg').value, degrees=True)
        self.odom_frame_ = self.get_parameter('odom_frame').value
        self.base_frame_ = self.get_parameter('base_frame').value
        self.use_local_time_ = bool(self.get_parameter('use_local_time').value)

        self.tf_broadcaster_ = TransformBroadcaster(self)
        self.create_subscription(RigidBodies, '/rigid_bodies', self.rigid_bodies_callback, 10)

        self.get_logger().info(
            f"Broadcasting TF {self.odom_frame_} -> {self.base_frame_} "
            f"from rigid body '{self.body_name_}'")

    def rigid_bodies_callback(self, msg):
        body = next((rb for rb in msg.rigidbodies if rb.rigid_body_name == self.body_name_), None)
        if body is None:
            names = [rb.rigid_body_name for rb in msg.rigidbodies]
            self.get_logger().warn(
                f"Rigid body '{self.body_name_}' not found. Seen: {names}",
                throttle_duration_sec=2.0)
            return

        pos = body.pose.position
        ori = body.pose.orientation

        # The OptiTrack driver doesn't pass on Motive's "tracking valid" flag: a body Motive
        # can't see arrives as exactly (0, 0, 0) with identity orientation. Don't broadcast
        # that, or SLAM stacks every scan at the origin; without TF it skips the scans instead.
        if (pos.x == 0.0 and pos.y == 0.0 and pos.z == 0.0
                and ori.x == 0.0 and ori.y == 0.0 and ori.z == 0.0):
            self.get_logger().warn(
                f"Rigid body '{self.body_name_}' is not being tracked by Motive "
                f"(pose is all zeros). Not publishing TF.",
                throttle_duration_sec=2.0)
            return

        # Same conversion as click_nav's mocap_pose_node, flattened to the floor plane for 2D SLAM
        r_mocap = R.from_quat([ori.x, ori.y, ori.z, ori.w])
        _, _, yaw = (self.correction_ * r_mocap).as_euler('xyz', degrees=False)

        t = TransformStamped()
        t.header.stamp = (self.get_clock().now().to_msg() if self.use_local_time_
                          else msg.header.stamp)
        t.header.frame_id = self.odom_frame_
        t.child_frame_id = self.base_frame_
        t.transform.translation.x = float(pos.x)
        t.transform.translation.y = float(pos.y)
        t.transform.translation.z = 0.0
        t.transform.rotation.z = math.sin(yaw / 2.0)
        t.transform.rotation.w = math.cos(yaw / 2.0)
        self.tf_broadcaster_.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = MocapTfNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
