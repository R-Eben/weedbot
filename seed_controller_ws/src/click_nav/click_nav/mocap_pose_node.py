#!/usr/bin/env python3
"""
mocap_pose_node.py

Converts OptiTrack rigid body data into a planar robot pose.

Subscribes:
    /rigid_bodies               mocap4r2_msgs/RigidBodies
Publishes:
    /differential_drive/pose    geometry_msgs/Pose2D   (x, y in m; theta in rad, CCW+)

Parameters:
    rigid_body_name  (str,   default '1')     name of the robot's rigid body in Motive
    yaw_offset_deg   (float, default -90.0)   rotation applied to the mocap orientation
                                              so theta=0 points along the robot's front
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose2D
from mocap4r2_msgs.msg import RigidBodies
from scipy.spatial.transform import Rotation as R


class MocapPoseNode(Node):
    def __init__(self):
        super().__init__('mocap_pose_node')

        self.declare_parameter('rigid_body_name', '1')
        self.declare_parameter('yaw_offset_deg', -90.0)

        self.body_name_ = str(self.get_parameter('rigid_body_name').value)
        self.correction_ = R.from_euler(
            'z', self.get_parameter('yaw_offset_deg').value, degrees=True)

        self.pose_pub_ = self.create_publisher(Pose2D, '/differential_drive/pose', 10)
        self.create_subscription(RigidBodies, '/rigid_bodies', self.rigid_bodies_callback, 10)

        self.get_logger().info(
            f"Publishing pose of rigid body '{self.body_name_}' on /differential_drive/pose")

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

        # Same conversion as waypoint_manager_node / virtual_twin_node
        r_mocap = R.from_quat([ori.x, ori.y, ori.z, ori.w])
        _, _, yaw = (self.correction_ * r_mocap).as_euler('xyz', degrees=False)

        pose = Pose2D()
        pose.x = float(pos.x)
        pose.y = float(pos.y)
        pose.theta = float(yaw)
        self.pose_pub_.publish(pose)


def main(args=None):
    rclpy.init(args=args)
    node = MocapPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()