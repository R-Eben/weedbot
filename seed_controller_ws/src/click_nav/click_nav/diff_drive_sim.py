#!/usr/bin/env python3
"""
diff_drive_sim.py

Kinematic simulator for a differential drive robot (Eben's Differential_Solver,
switched to geometry_msgs/Pose2D). Stands in for OptiTrack + motors so the GUI and
controller can be tested with the robot sitting still.

Subscribes:
    /differential_drive/cmd_vel   geometry_msgs/Twist
Publishes:
    /differential_drive/pose      geometry_msgs/Pose2D

Parameters:
    start_x, start_y, start_theta  (float, default 0.0)  initial pose
    cmd_timeout                    (float, default 0.5)  s without cmd_vel -> v = w = 0
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose2D, Twist
from scipy.integrate import solve_ivp

DT = 0.02   # 50 Hz


class Differential_Solver(Node):

    def __init__(self):
        super().__init__("differential_solver")

        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_theta', 0.0)
        self.declare_parameter('cmd_timeout', 0.5)

        self.pose_ = Pose2D()
        self.pose_.x = float(self.get_parameter('start_x').value)
        self.pose_.y = float(self.get_parameter('start_y').value)
        self.pose_.theta = float(self.get_parameter('start_theta').value)
        self.cmd_timeout_ = self.get_parameter('cmd_timeout').value

        self.velocity_ = Twist()
        self.last_cmd_time_ = self.get_clock().now()

        self.pose_output_publisher_ = self.create_publisher(Pose2D, "/differential_drive/pose", 10)
        self.create_subscription(Twist, "/differential_drive/cmd_vel", self.velocity_callback, 10)

        self.create_timer(DT, self.control_loop)
        self.get_logger().info("differential drive simulator has been started.")

    def velocity_callback(self, velocity: Twist):
        self.velocity_ = velocity
        self.last_cmd_time_ = self.get_clock().now()

    # function passed into solve_ivp (t=t, current_state=y)
    def differential_drive_(self, t, current_state):
        x, y, theta = current_state
        v, w = self.velocity_.linear.x, self.velocity_.angular.z
        return [v * np.cos(theta),
                v * np.sin(theta),
                w]

    def control_loop(self):
        # Like the real motor node: stop if commands go silent
        if (self.get_clock().now() - self.last_cmd_time_).nanoseconds / 1e9 > self.cmd_timeout_:
            self.velocity_ = Twist()

        input_pose = [self.pose_.x, self.pose_.y, self.pose_.theta]
        solution = solve_ivp(self.differential_drive_, (0.0, DT), input_pose)
        output_pose = Pose2D()
        output_pose.x = float(solution.y[0, -1])
        output_pose.y = float(solution.y[1, -1])
        theta = float(solution.y[2, -1])
        output_pose.theta = math.atan2(math.sin(theta), math.cos(theta))   # wrap to (-pi, pi]
        self.pose_output_publisher_.publish(output_pose)
        self.pose_ = output_pose


def main(args=None):
    rclpy.init(args=args)
    node = Differential_Solver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
