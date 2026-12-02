"""
optical_path_following_node.py  —  Blue tape follower using Arducam feed.

Core approach
-------------
The frame is physically CROPPED to the bottom ROI_FRACTION of the image
before any HSV conversion or masking.  This is the only reliable way to
guarantee that background objects in the upper portion of the frame are
never seen by the detector — mask[:cutoff, :] = 0 still runs HSV on the
full frame and is vulnerable to edge cases.

Recovery spin
-------------
Recovery spin is gated on wall-clock time (RECOVERY_SPIN_DELAY_SEC), NOT
frame count.  This prevents startup races where ROS time vs monotonic time
mismatches cause an immediate spin.

PID reset
---------
PID is reset whenever the node detects it has been inactive (gap between
control ticks > INTERRUPTION_GAP_SEC).  State is also explicitly zeroed
at init.
"""
from __future__ import annotations
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import numpy as np
from ml_red_controller.PID import PID

SENSOR_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=2,
)

# ===========================================================================
# Colour thresholds — update from arducam_color_sampler.py
# ===========================================================================
LOWER_BLUE = np.array([69,  16, 159])
UPPER_BLUE = np.array([110, 103, 223])

# ===========================================================================
# ROI — only the BOTTOM fraction of the frame is ever processed.
# Everything above is physically discarded before HSV conversion.
# 0.40 = bottom 40 % of the frame.  Raise if tape gets clipped at the top
# of the ROI; lower if background still appears.
# ===========================================================================
ROI_FRACTION = 0.40

MIN_TAPE_AREA = 800

# ===========================================================================
# Control
# ===========================================================================
BASE_SPEED         = 35.0
MAX_ACTUATOR_INPUT = 50.0

PID_KP  = 0.25
PID_KI  = 0.01
PID_KD  = 0.06
PID_N   = 10.0
PID_KAW = 0.5

# ===========================================================================
# Recovery spin
# ===========================================================================
RECOVERY_SPIN_SPEED = 30.0

# -1.0 = CCW (left back, right fwd) — away from background tables.
# Flip to +1.0 if your arena layout requires CW.
RECOVERY_SPIN_DIR = -1.0

# Wait this many seconds of continuous tape-loss before starting spin.
# Prevents startup race conditions and brief occlusions from triggering spin.
RECOVERY_SPIN_DELAY_SEC = 0.5

# ===========================================================================
# Timing
# ===========================================================================
FRAME_TIMEOUT_SEC    = 1.0
INTERRUPTION_GAP_SEC = 0.5


class OpticalPathNode(Node):

    def __init__(self):
        super().__init__('optical_path_follower_node')

        self.cmd_pub = self.create_publisher(
            Float32MultiArray, '/vision/optical_cmd', 10)

        self.bridge         = CvBridge()
        self.latest_frame:  np.ndarray | None = None
        self.last_frame_ns: int = 0

        self.create_subscription(
            Image, '/vision/arducam_raw', self._frame_cb, SENSOR_QOS)

        self.pid_steer = PID(
            Kp=PID_KP, Ki=PID_KI, Kd=PID_KD,
            N=PID_N, Ts=1.0 / 30.0,
            umax=MAX_ACTUATOR_INPUT, umin=-MAX_ACTUATOR_INPUT,
            Kaw=PID_KAW,
        )
        self._reset_pid()

        # Use monotonic time for all gap/delay tracking — immune to ROS
        # clock jumps and startup races.
        self._last_tick_mono:   float = 0.0   # monotonic time of last active tick
        self._tape_lost_since:  float = 0.0   # monotonic time tape was first lost
        self._tape_currently_lost: bool = False

        self.create_timer(1.0 / 30.0, self._control_loop)
        self.get_logger().info(
            f"Optical Path Tracking initialised.  "
            f"ROI: bottom {ROI_FRACTION*100:.0f}% of frame.  "
            f"Recovery: {'CCW' if RECOVERY_SPIN_DIR < 0 else 'CW'} "
            f"after {RECOVERY_SPIN_DELAY_SEC}s tape loss.")

    # -----------------------------------------------------------------------

    def _frame_cb(self, msg: Image) -> None:
        self.latest_frame  = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='bgr8')
        self.last_frame_ns = self.get_clock().now().nanoseconds

    def _reset_pid(self) -> None:
        self.pid_steer.istate             = 0.0
        self.pid_steer.dstate             = 0.0
        self.pid_steer.error_prev         = 0.0
        self.pid_steer.actuatorError_prev = 0.0

    # -----------------------------------------------------------------------

    def _control_loop(self) -> None:
        now_ros   = self.get_clock().now().nanoseconds
        now_mono  = time.monotonic()

        age_sec = (now_ros - self.last_frame_ns) / 1e9
        if self.latest_frame is None or age_sec > FRAME_TIMEOUT_SEC:
            self.get_logger().warn(
                "No fresh Arducam frame — halting.",
                throttle_duration_sec=2.0)
            self._publish_wheels(0.0, 0.0)
            self._last_tick_mono = 0.0
            return

        # PID reset if we were paused (GTG, IDLE, TELEOP, etc.)
        if self._last_tick_mono > 0.0:
            gap = now_mono - self._last_tick_mono
            if gap > INTERRUPTION_GAP_SEC:
                self._reset_pid()
                self._tape_currently_lost = False
                self.get_logger().info(
                    f"[OPTICAL] PID reset — was paused for {gap:.2f}s.")

        self._last_tick_mono = now_mono

        frame = self.latest_frame
        h, w  = frame.shape[:2]

        # -------------------------------------------------------------------
        # PHYSICAL CROP — discard the top (1 - ROI_FRACTION) of the frame.
        # After this, 'roi' is all the detector ever sees.
        # -------------------------------------------------------------------
        roi_top = int(h * (1.0 - ROI_FRACTION))
        roi     = frame[roi_top:, :]          # shape: (h*ROI_FRACTION, w, 3)
        roi_h, roi_w = roi.shape[:2]

        hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)
        mask = cv2.erode(mask,  None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) >= MIN_TAPE_AREA]

        if valid:
            # Lowest centroid in the ROI = closest tape
            def _cy(c):
                M = cv2.moments(c)
                return int(M['m01'] / M['m00']) if M['m00'] > 0 else 0

            best = max(valid, key=_cy)
            M    = cv2.moments(best)

            if self._tape_currently_lost:
                self.get_logger().info("[OPTICAL] Tape re-acquired.")
            self._tape_currently_lost = False

            cx      = int(M['m10'] / M['m00'])
            error_x = (roi_w / 2.0) - cx

            self.get_logger().info(
                f"[OPTICAL] cx={cx}  error_x={error_x:.1f}  blobs={len(valid)}",
                throttle_duration_sec=0.5)

            correction = self.pid_steer.update(setpoint=error_x, output=0.0)
            wl = BASE_SPEED - correction
            wr = BASE_SPEED + correction
            mag = max(abs(wl), abs(wr))
            if mag > MAX_ACTUATOR_INPUT:
                wl *= MAX_ACTUATOR_INPUT / mag
                wr *= MAX_ACTUATOR_INPUT / mag

            self._publish_wheels(wl, wr)

        else:
            # No tape in ROI.
            if not self._tape_currently_lost:
                self._tape_currently_lost = True
                self._tape_lost_since     = now_mono
                self.get_logger().info("[OPTICAL] Tape lost — starting delay.")

            lost_for = now_mono - self._tape_lost_since

            if lost_for < RECOVERY_SPIN_DELAY_SEC:
                # Still within the grace window — hold still.
                self.get_logger().info(
                    f"[OPTICAL] No tape — holding ({lost_for:.2f}/"
                    f"{RECOVERY_SPIN_DELAY_SEC:.2f}s).",
                    throttle_duration_sec=0.3)
                self._publish_wheels(0.0, 0.0)
            else:
                # Grace window expired — spin to search.
                self.get_logger().warn(
                    f"[OPTICAL] Tape lost {lost_for:.1f}s — "
                    f"spinning {'CCW' if RECOVERY_SPIN_DIR < 0 else 'CW'}.",
                    throttle_duration_sec=2.0)
                wl = -RECOVERY_SPIN_SPEED * RECOVERY_SPIN_DIR
                wr =  RECOVERY_SPIN_SPEED * RECOVERY_SPIN_DIR
                self._publish_wheels(wl, wr)

    # -----------------------------------------------------------------------

    def _publish_wheels(self, left: float, right: float) -> None:
        msg = Float32MultiArray()
        msg.data = [float(left), float(right)]
        self.cmd_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = OpticalPathNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()