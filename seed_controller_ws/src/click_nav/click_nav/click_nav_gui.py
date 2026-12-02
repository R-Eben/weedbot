#!/usr/bin/env python3
"""
click_nav_gui.py

Top-down map of the robot. Left-click to send a goal, right-click or the
Stop button to cancel. Works over `ssh -X`.

Subscribes:
    /differential_drive/pose          geometry_msgs/Pose2D
    /differential_drive/goal_reached  std_msgs/Bool
Publishes:
    /differential_drive/pose_target   geometry_msgs/Pose2D
    /differential_drive/cancel        std_msgs/Empty

Parameters:
    x_min, x_max, y_min, y_max  (float)  map limits in meters (default fits the mocap arena)
    trail_length                (int,   default 600)  pose history points drawn
    refresh_hz                  (float, default 10.0) redraw rate; lower it if ssh -X lags

Closing the window cancels the current goal.
"""
import math
import threading
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.widgets import Button

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from geometry_msgs.msg import Pose2D
from std_msgs.msg import Bool, Empty

POSE_STALE_S = 1.0
ROBOT_LENGTH = 0.30   # m, size of the drawn triangle
ROBOT_WIDTH = 0.20


class ClickNavGui(Node):
    def __init__(self):
        super().__init__('click_nav_gui')

        self.declare_parameter('x_min', -2.5)
        self.declare_parameter('x_max', 2.5)
        self.declare_parameter('y_min', -1.75)
        self.declare_parameter('y_max', 1.75)
        self.declare_parameter('trail_length', 600)
        self.declare_parameter('refresh_hz', 10.0)

        self.pose_ = None
        self.pose_time_ = None
        self.target_ = None
        self.status_ = "Click the map to send a goal."
        self.trail_ = deque(maxlen=int(self.get_parameter('trail_length').value))
        self.lock_ = threading.Lock()

        self.target_pub_ = self.create_publisher(Pose2D, '/differential_drive/pose_target', 10)
        self.cancel_pub_ = self.create_publisher(Empty, '/differential_drive/cancel', 10)
        self.create_subscription(Pose2D, '/differential_drive/pose', self.pose_callback, 10)
        self.create_subscription(Bool, '/differential_drive/goal_reached', self.reached_callback, 10)

        self.build_figure()

    # ---------------- ROS callbacks (spin thread) ----------------

    def pose_callback(self, msg):
        with self.lock_:
            self.pose_ = msg
            self.pose_time_ = self.get_clock().now()
            if not self.trail_ or math.hypot(msg.x - self.trail_[-1][0],
                                             msg.y - self.trail_[-1][1]) > 0.01:
                self.trail_.append((msg.x, msg.y))

    def reached_callback(self, msg):
        if msg.data:
            with self.lock_:
                if self.target_ is not None:
                    self.status_ = f"Arrived at ({self.target_[0]:.2f}, {self.target_[1]:.2f})."
                self.target_ = None

    # ---------------- Actions ----------------

    def send_goal(self, x, y):
        goal = Pose2D()
        goal.x, goal.y = float(x), float(y)
        self.target_pub_.publish(goal)
        with self.lock_:
            self.target_ = (goal.x, goal.y)
            self.status_ = f"Driving to ({goal.x:.2f}, {goal.y:.2f})"
        self.get_logger().info(f"Goal sent: ({goal.x:.2f}, {goal.y:.2f})")

    def cancel(self, *_):
        self.cancel_pub_.publish(Empty())
        with self.lock_:
            self.target_ = None
            self.status_ = "Stopped."
        self.get_logger().info("Goal cancelled.")

    # ---------------- Figure ----------------

    def build_figure(self):
        self.fig = plt.figure("Click to Drive", figsize=(8, 6.5))
        self.ax = self.fig.add_axes([0.08, 0.15, 0.88, 0.78])

        p = lambda n: self.get_parameter(n).value
        self.ax.set_xlim(p('x_min'), p('x_max'))
        self.ax.set_ylim(p('y_min'), p('y_max'))
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('x (m)')
        self.ax.set_ylabel('y (m)')
        self.ax.set_title('Left-click: go here     Right-click: stop')

        (self.trail_line_,) = self.ax.plot([], [], '-', color='0.6', lw=1)
        (self.path_line_,) = self.ax.plot([], [], '--', color='tab:red', lw=1.2)
        (self.target_marker_,) = self.ax.plot([], [], 'x', color='tab:red', ms=12, mew=2.5)
        self.robot_patch_ = Polygon([[0, 0]] * 3, closed=True, fc='tab:green',
                                    ec='black', visible=False)
        self.ax.add_patch(self.robot_patch_)

        self.info_text_ = self.fig.text(0.08, 0.04, "", family='monospace', fontsize=9, va='center')

        stop_ax = self.fig.add_axes([0.80, 0.015, 0.16, 0.06])
        self.stop_button_ = Button(stop_ax, 'STOP', color='#f4a0a0', hovercolor='#e06060')
        self.stop_button_.on_clicked(self.cancel)

        self.fig.canvas.mpl_connect('button_press_event', self.on_click)

    def on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        # ignore clicks while the toolbar's zoom/pan tool is active
        toolbar = getattr(self.fig.canvas.manager, 'toolbar', None)
        if toolbar is not None and getattr(toolbar, 'mode', ''):
            return
        if event.button == 1:
            self.send_goal(event.xdata, event.ydata)
        elif event.button == 3:
            self.cancel()

    def redraw(self):
        with self.lock_:
            pose, pose_time, target = self.pose_, self.pose_time_, self.target_
            trail = list(self.trail_)
            status = self.status_

        if trail:
            xs, ys = zip(*trail)
            self.trail_line_.set_data(xs, ys)

        stale = pose_time is None or \
            (self.get_clock().now() - pose_time).nanoseconds / 1e9 > POSE_STALE_S

        if pose is not None:
            c, s = math.cos(pose.theta), math.sin(pose.theta)
            pts = [(ROBOT_LENGTH / 2, 0.0), (-ROBOT_LENGTH / 2, ROBOT_WIDTH / 2),
                   (-ROBOT_LENGTH / 2, -ROBOT_WIDTH / 2)]
            self.robot_patch_.set_xy([(pose.x + c * px - s * py, pose.y + s * px + c * py)
                                      for px, py in pts])
            self.robot_patch_.set_facecolor('0.7' if stale else 'tab:green')
            self.robot_patch_.set_visible(True)

        if target is not None:
            self.target_marker_.set_data([target[0]], [target[1]])
            if pose is not None:
                self.path_line_.set_data([pose.x, target[0]], [pose.y, target[1]])
        else:
            self.target_marker_.set_data([], [])
            self.path_line_.set_data([], [])

        if pose is None:
            line1 = "No pose yet on /differential_drive/pose"
        else:
            line1 = f"x={pose.x:+.2f} m  y={pose.y:+.2f} m  heading={math.degrees(pose.theta):+6.1f}°"
            if target is not None:
                line1 += f"   dist={math.hypot(target[0] - pose.x, target[1] - pose.y):.2f} m"
        line2 = "POSE LOST (robot not tracked)" if (stale and pose is not None) else status
        self.info_text_.set_text(f"{line1}\n{line2}")
        self.info_text_.set_color('tab:red' if stale else 'black')


def main(args=None):
    rclpy.init(args=args)
    node = ClickNavGui()

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    period = 1.0 / node.get_parameter('refresh_hz').value
    try:
        plt.show(block=False)
        while rclpy.ok() and plt.fignum_exists(node.fig.number):
            node.redraw()
            plt.pause(period)
    except KeyboardInterrupt:
        pass
    finally:
        node.cancel()   # never leave the robot driving with no GUI
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()