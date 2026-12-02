#!/usr/bin/env python3
"""
diff_drive_controller.py

Go-to-goal controller for a differential drive robot (based on Eben's turtlesim
Differential_Controller, adapted for the real robot).

Subscribes:
    /differential_drive/pose          geometry_msgs/Pose2D   current pose
    /differential_drive/pose_target   geometry_msgs/Pose2D   goal (theta ignored)
    /differential_drive/cancel        std_msgs/Empty         stop and drop the goal
Publishes:
    /differential_drive/cmd_vel       geometry_msgs/Twist    linear.x (m/s), angular.z (rad/s)
    /differential_drive/goal_reached  std_msgs/Bool          True once per arrival
    /differential_drive/linear_error  std_msgs/Float64       debug
    /differential_drive/angular_error std_msgs/Float64       debug

Changes from the turtlesim version:
  * Stops (zero Twist) inside goal_tolerance instead of orbiting the goal.
  * Turns in place when the heading error is larger than pivot_threshold_deg,
    and scales forward speed by cos(heading error) otherwise, so it never
    drives away from a goal that is behind it.
  * Speed limits are parameters with real-robot defaults (was 4 m/s, 6 rad/s).
  * Resets both PIDs on a new goal and skips the derivative on the first step
    (no derivative kick).
  * Stops if the pose stops updating (e.g. OptiTrack loses the robot).
  * Uses geometry_msgs/Pose2D instead of turtlesim/Pose (same x, y, theta fields).

All gains/limits can be changed live, e.g.:
    ros2 param set /differential_controller angular_kp 3.0
"""
import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose2D, Twist
from std_msgs.msg import Bool, Empty, Float64
from rcl_interfaces.msg import SetParametersResult


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class PID:
    def __init__(self, kP, kI, kD, i_limit=1.0):
        self.kP = kP
        self.kI = kI
        self.kD = kD
        self.i_limit = i_limit     # clamp on the integral term (anti-windup)
        self.reset()

    def compute(self, error, dt):
        self.integral = clamp(self.integral + error * dt, -self.i_limit, self.i_limit)
        if self.last_error is None or dt <= 0.0:
            derivative = 0.0
        else:
            derivative = (error - self.last_error) / dt
        self.last_error = error
        return self.kP * error + self.kI * self.integral + self.kD * derivative

    def reset(self):
        self.integral = 0.0
        self.last_error = None


class Differential_Controller(Node):

    def __init__(self):
        super().__init__("differential_controller")

        # PID gains (your turtlesim values as a starting point)
        self.declare_parameter('linear_kp', 3.0)
        self.declare_parameter('linear_ki', 0.0)
        self.declare_parameter('linear_kd', 0.25)
        self.declare_parameter('angular_kp', 4.0)
        self.declare_parameter('angular_ki', 0.0)
        self.declare_parameter('angular_kd', 0.25)

        # Limits and behavior
        self.declare_parameter('max_linear', 0.30)           # m/s
        self.declare_parameter('max_angular', 2.8)           # rad/s
        self.declare_parameter('goal_tolerance', 0.10)       # m
        self.declare_parameter('pivot_threshold_deg', 30.0)  # turn in place above this
        self.declare_parameter('pose_timeout', 0.5)          # s without pose -> stop
        self.declare_parameter('rate_hz', 20.0)

        self.linear_PID_ = PID(
            self.get_parameter('linear_kp').value,
            self.get_parameter('linear_ki').value,
            self.get_parameter('linear_kd').value,
        )
        self.angular_PID_ = PID(
            self.get_parameter('angular_kp').value,
            self.get_parameter('angular_ki').value,
            self.get_parameter('angular_kd').value,
        )
        self.max_linear_ = self.get_parameter('max_linear').value
        self.max_angular_ = self.get_parameter('max_angular').value
        self.goal_tol_ = self.get_parameter('goal_tolerance').value
        self.pivot_thresh_ = math.radians(self.get_parameter('pivot_threshold_deg').value)
        self.pose_timeout_ = self.get_parameter('pose_timeout').value

        self.pose_ = None
        self.pose_time_ = None
        self.target_pose_ = None

        self.vel_publisher_ = self.create_publisher(Twist, "/differential_drive/cmd_vel", 10)
        self.reached_publisher_ = self.create_publisher(Bool, "/differential_drive/goal_reached", 10)
        self.create_subscription(Pose2D, "/differential_drive/pose", self.pose_callback, 10)
        self.create_subscription(Pose2D, "/differential_drive/pose_target", self.target_callback, 10)
        self.create_subscription(Empty, "/differential_drive/cancel", self.cancel_callback, 10)

        # debug
        self.linear_error_publisher_ = self.create_publisher(Float64, "/differential_drive/linear_error", 10)
        self.angular_error_publisher_ = self.create_publisher(Float64, "/differential_drive/angular_error", 10)

        self.control_timer_ = self.create_timer(
            1.0 / self.get_parameter('rate_hz').value, self.control_loop)
        self.last_time_ = self.get_clock().now()

        self.add_on_set_parameters_callback(self.update_params_callback)
        self.get_logger().info("differential drive controller has been started.")

    # for live tuning
    def update_params_callback(self, params):
        for p in params:
            if p.name == 'linear_kp':
                self.linear_PID_.kP = p.value
            elif p.name == 'linear_ki':
                self.linear_PID_.kI = p.value
            elif p.name == 'linear_kd':
                self.linear_PID_.kD = p.value
            elif p.name == 'angular_kp':
                self.angular_PID_.kP = p.value
            elif p.name == 'angular_ki':
                self.angular_PID_.kI = p.value
            elif p.name == 'angular_kd':
                self.angular_PID_.kD = p.value
            elif p.name == 'max_linear':
                self.max_linear_ = p.value
            elif p.name == 'max_angular':
                self.max_angular_ = p.value
            elif p.name == 'goal_tolerance':
                self.goal_tol_ = p.value
            elif p.name == 'pivot_threshold_deg':
                self.pivot_thresh_ = math.radians(p.value)
            elif p.name == 'pose_timeout':
                self.pose_timeout_ = p.value
        return SetParametersResult(successful=True)

    def pose_callback(self, pose: Pose2D):
        self.pose_ = pose
        self.pose_time_ = self.get_clock().now()

    def target_callback(self, target: Pose2D):
        self.target_pose_ = target
        self.linear_PID_.reset()
        self.angular_PID_.reset()
        self.get_logger().info(f"New goal: ({target.x:.2f}, {target.y:.2f})")

    def cancel_callback(self, _msg):
        if self.target_pose_ is not None:
            self.get_logger().info("Goal cancelled.")
        self.target_pose_ = None
        self.stop()

    def stop(self):
        self.vel_publisher_.publish(Twist())   # all zeros

    def control_loop(self):
        now = self.get_clock().now()
        dt = (now - self.last_time_).nanoseconds / 1e9
        self.last_time_ = now

        if self.target_pose_ is None:
            return

        # Safety: no pose, or pose went stale -> stop (but keep the goal)
        if self.pose_ is None or \
                (now - self.pose_time_).nanoseconds / 1e9 > self.pose_timeout_:
            self.stop()
            self.get_logger().warn("No recent pose, holding still.", throttle_duration_sec=2.0)
            return

        if dt <= 0.0:
            return

        dx = self.target_pose_.x - self.pose_.x
        dy = self.target_pose_.y - self.pose_.y
        linear_error = math.hypot(dx, dy)
        angle_to_target = math.atan2(dy, dx)
        angular_error = angle_to_target - self.pose_.theta
        # Normalize angle to [-pi, pi]
        angular_error = math.atan2(math.sin(angular_error), math.cos(angular_error))

        self.linear_error_publisher_.publish(Float64(data=float(linear_error)))
        self.angular_error_publisher_.publish(Float64(data=float(angular_error)))

        # Arrived
        if linear_error < self.goal_tol_:
            self.stop()
            self.target_pose_ = None
            self.reached_publisher_.publish(Bool(data=True))
            self.get_logger().info(
                f"Goal reached ({linear_error * 100:.1f} cm from target).")
            return

        cmd = Twist()
        cmd.angular.z = clamp(self.angular_PID_.compute(angular_error, dt),
                              -self.max_angular_, self.max_angular_)

        if abs(angular_error) > self.pivot_thresh_:
            # Facing too far off: turn in place first
            cmd.linear.x = 0.0
            self.linear_PID_.reset()
        else:
            v = self.linear_PID_.compute(linear_error, dt)
            v *= max(0.0, math.cos(angular_error))   # slow down while still turning
            cmd.linear.x = clamp(v, 0.0, self.max_linear_)

        self.vel_publisher_.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = Differential_Controller()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
