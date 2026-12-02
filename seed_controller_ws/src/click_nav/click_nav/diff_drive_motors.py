#!/usr/bin/env python3
"""
diff_drive_motors.py

Turns velocity commands into Sabertooth wheel commands.

Subscribes:
    /differential_drive/cmd_vel   geometry_msgs/Twist  linear.x (m/s), angular.z (rad/s, CCW+)

Wheel speeds:   v_left = v - w*L,   v_right = v + w*L   (L = half track width)
Motor units:    cmd = v_wheel / speed_to_mps            (Sabertooth units, -100..100)

The command is sent on a fixed timer (rate_hz) so the Sabertooth driver's
acceleration ramp runs at the rate it was told. If no cmd_vel arrives for
cmd_timeout seconds, the robot ramps to zero and the motors are switched off.

Parameters:
    half_track_width (float, default 0.178)  m, from weed_detection/drive_controller_node
    speed_to_mps     (float, default 0.01)   m/s per Sabertooth unit, same source
    max_actuator     (float, default 50.0)   largest command sent (path follower used 50)
    min_actuator     (float, default 15.0)   smallest non-zero command, to overcome
                                             stiction. Applied to the faster wheel and
                                             the slower one scaled with it, so the turn
                                             ratio is kept. Set 0 to disable. TUNE THIS.
    cmd_timeout      (float, default 0.5)    s
    rate_hz          (float, default 20.0)
"""
import atexit

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist

from click_nav import sabertooth as st


class DiffDriveMotors(Node):
    def __init__(self):
        super().__init__('diff_drive_motors')

        self.declare_parameter('half_track_width', 0.178)
        self.declare_parameter('speed_to_mps', 0.01)
        self.declare_parameter('max_actuator', 50.0)
        self.declare_parameter('min_actuator', 15.0)
        self.declare_parameter('cmd_timeout', 0.5)
        self.declare_parameter('rate_hz', 20.0)

        self.L_ = self.get_parameter('half_track_width').value
        self.k_ = self.get_parameter('speed_to_mps').value
        self.max_ = self.get_parameter('max_actuator').value
        self.min_ = self.get_parameter('min_actuator').value
        self.timeout_ = self.get_parameter('cmd_timeout').value
        rate = self.get_parameter('rate_hz').value

        # Same convention as path_follower_node: (True, True) ->
        #   forward = (+, +), turn left (CCW) = (-, +)
        self.motor_ = st.SaberToothMotorDriver(True, True, call_rate_hz=rate)
        atexit.register(self.motor_.all_motors_off)

        self.cmd_ = Twist()
        self.last_cmd_time_ = None
        self.motors_off_ = True

        self.create_subscription(Twist, '/differential_drive/cmd_vel', self.cmd_callback, 10)
        self.create_timer(1.0 / rate, self.update)
        self.get_logger().info("Motors initialized. Waiting for /differential_drive/cmd_vel ...")

    def cmd_callback(self, msg):
        self.cmd_ = msg
        self.last_cmd_time_ = self.get_clock().now()

    def wheel_commands(self, v, w):
        left = (v - w * self.L_) / self.k_
        right = (v + w * self.L_) / self.k_

        peak = max(abs(left), abs(right))
        if peak < 0.5:                       # effectively zero
            return 0.0, 0.0
        if peak > self.max_:                 # too fast: scale both down
            scale = self.max_ / peak
        elif peak < self.min_:               # too slow to move: scale both up
            scale = self.min_ / peak
        else:
            scale = 1.0
        return left * scale, right * scale

    def update(self):
        stale = self.last_cmd_time_ is None or \
            (self.get_clock().now() - self.last_cmd_time_).nanoseconds / 1e9 > self.timeout_

        if stale:
            if self.motors_off_:
                return
            # ramp down, then hard off once stopped
            self.motor_.updateMotorSpeed(0.0, 0.0)
            if abs(self.motor_.get_motor1_speed()) < 1e-3 and abs(self.motor_.get_motor2_speed()) < 1e-3:
                self.motor_.all_motors_off()
                self.motors_off_ = True
                self.get_logger().info("cmd_vel stopped, motors off.")
            return

        self.motors_off_ = False
        left, right = self.wheel_commands(self.cmd_.linear.x, self.cmd_.angular.z)
        self.motor_.updateMotorSpeed(left, right)
        self.get_logger().info(
            f"v={self.cmd_.linear.x:.2f} m/s  w={self.cmd_.angular.z:.2f} rad/s  "
            f"-> L={left:.1f}  R={right:.1f}",
            throttle_duration_sec=1.0)

    def destroy_node(self):
        self.motor_.all_motors_off()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DiffDriveMotors()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
