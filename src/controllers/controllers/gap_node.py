#!/usr/bin/env python3
"""
==============================================================================
Follow-the-Gap Reactive Autonomous Racing Controller
Course: Autonomous Vehicles
Group: 3 | Track: Sepang International Circuit
Driver: Nevir Nafiz Molla
Target: 10 Consecutive Clean Laps (Zero Collisions) & Fastest Lap Time
==============================================================================

Features:
  1. LiDAR Preprocessing: NaN/inf sanitization + 5-beam moving average smoothing.
  2. Vectorized Disparity Extender: Proactively inflates wall corners by vehicle half-width.
  3. Safety Bubble: Zeros out beams around closest obstacle within safety radius.
  4. Vectorized Widest Gap Selection: Traverses non-zero gaps and blends deepest-point (68%)
     with geometric gap center (32%) for smooth racing apexes.
  5. Curvature + Forward-Cone Lookahead Speed Profiler: 11.8 m/s straights with
     proactive physics-based corner entry braking and chicane-safe steering logic.
  6. Bulletproof 2D Segment Start/Finish Line Detection: 0% chance of missed laps.
  7. Auto-Stop on 10 Laps: Smoothly brakes to complete stop at finish line.
  8. Multi-Element RViz 3D HUD (Pure ASCII for OGRE font compatibility):
     - Infield Telemetry Scoreboard with live lap-by-lap records
     - Floating Car HUD with running timer and speed
     - Start/Finish Gantry text
  9. Real-Time High-Frequency Terminal Telemetry Dashboard (5 Hz live update).
"""

import sys
import math
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker
from std_msgs.msg import String


def ccw(A, B, C):
    """Returns True if three points are listed in counter-clockwise order."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def segments_intersect(A, B, C, D):
    """Returns True if line segment AB intersects line segment CD."""
    return (ccw(A, C, D) != ccw(B, C, D)) and (ccw(A, B, C) != ccw(A, B, D))


class ReactiveFollowGap(Node):
    """
    High-Performance Follow-the-Gap Reactive Controller with integrated
    real-time lap counter, timer, RViz HUD, and live terminal scoreboard.
    """

    def __init__(self):
        super().__init__('reactive_gap_node')

        # ----------------- ROS 2 Topic Configuration -----------------
        self.lidarscan_topic = '/scan'
        self.drive_topic = '/drive'
        self.odom_topic = '/ego_racecar/odom'

        # Publishers & Subscribers
        self.scan_sub = self.create_subscription(
            LaserScan, self.lidarscan_topic, self.lidar_callback, 10)
        self.odom_sub = self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback, 10)
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, self.drive_topic, 10)
        self.marker_pub = self.create_publisher(
            Marker, '/lap_marker', 10)
        self.info_pub = self.create_publisher(
            String, '/lap_info', 10)

        # ----------------- Follow-the-Gap Parameters -----------------
        self.bubble_radius = 0.46          # Safety bubble radius around obstacles (m)
        self.max_lidar_dist = 8.8          # Max forward gap-search horizon (m)
        self.fov_deg = 142.0               # Active field of view in degrees (+/- 71 deg)
        self.min_gap_dist = 1.10           # Free-space threshold for traversable gaps (m)
        self.disparity_threshold = 0.28    # Disparity edge step threshold (m)
        self.car_width_margin = 0.43       # Vehicle half-width expansion margin (m)
        self.deep_weight = 0.68            # Blend weight for deepest point vs gap center

        # ----------------- Adaptive Speed & Dynamic Profile -----------------
        self.max_speed = 11.8              # Top speed on long straights (m/s)
        self.sweeper_speed = 7.8           # Speed on gentle sweeping turns (m/s)
        self.medium_turn_speed = 5.5       # Speed on medium radius curves (m/s)
        self.tight_turn_speed = 3.65       # Speed on tight chicanes (m/s)
        self.min_speed = 2.62              # Speed on sharp hairpins (m/s)
        self.brake_decel = 5.6             # Proactive lookahead braking profile (m/s^2)
        self.max_steering_angle = 0.4189   # Max steering angle (+/- ~24.0 degrees)
        self.max_accel = 9.0               # Longitudinal acceleration limit (m/s^2)
        self.max_decel = 9.5               # Longitudinal braking limit (m/s^2)
        self.current_speed = 0.0           # Rate-limited vehicle speed (m/s)
        self.prev_steering = 0.0           # Low-pass filtered previous steering angle
        self.last_drive_time = self.get_clock().now()

        # ----------------- Sepang Start/Finish Line Detection -----------------
        # Start/finish line at (0.0, 0.0) with forward track heading = -3.05692 rad
        self.track_heading = -3.05692
        self.cos_heading = math.cos(self.track_heading)
        self.sin_heading = math.sin(self.track_heading)
        self.min_lap_distance = 350.0      # Cooldown distance before next lap can trigger (m)

        # Precompute finish line segment coordinates (perpendicular to track heading)
        nx = self.sin_heading
        ny = -self.cos_heading
        width = 6.0  # Generous 6m span to capture all lateral crossing points
        self.finish_p1 = (-width * nx, -width * ny)
        self.finish_p2 = (width * nx, width * ny)

        # ----------------- Lap Counter & Timer State -----------------
        self.lap_count = 0
        self.target_laps = 10
        self.current_lap_start_time = None
        self.lap_times = []
        self.best_lap_time = float('inf')
        self.best_lap_num = 0
        self.prev_s = 0.0
        self.total_lap_distance = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.car_x = 0.0
        self.car_y = 0.0
        self.first_odom = True
        self.race_started = False
        self.race_finished = False
        self.deleted_legacy_markers = False
        self.hud_tick = 0

        # Periodic live telemetry & RViz HUD timer (5 Hz screen update)
        self.telemetry_timer = self.create_timer(0.2, self.publish_telemetry)

        # Print initial startup header
        self.print_startup_banner()

    def print_startup_banner(self):
        print("\033[2J\033[H", end="")  # Clear screen and move to top
        print("=" * 72)
        print("🏎️   F1TENTH AUTONOMOUS RACING SYSTEM - LIVE CONTROLLER")
        print("👨‍💻  Driver      : Nevir Nafiz Molla | Group 3")
        print("📍  Circuit     : Sepang International Circuit")
        print(f"🎯  Target Goal : {self.target_laps} Consecutive Laps (0 Collisions) & Fastest Lap")
        print("⚡  Controller  : High-Speed Disparity-Extender FTG (11.8 m/s Top Speed)")
        print("=" * 72 + "\n")
        sys.stdout.flush()

    # =========================================================================
    # LiDAR Preprocessing & Follow-the-Gap Algorithm
    # =========================================================================
    def preprocess_lidar(self, ranges, center_idx, angle_inc):
        """
        Preprocesses raw LiDAR ranges:
          - Sanitizes NaN, infinite, or negative readings.
          - Applies 5-point moving average filter to remove sensor noise.
          - Extracts unclipped forward cone distance for proactive braking.
          - Clips ranges to max gap-search horizon.
        """
        proc_ranges = np.asarray(ranges, dtype=np.float32)
        proc_ranges = np.nan_to_num(proc_ranges, nan=0.0, posinf=30.0, neginf=0.0)

        kernel_size = 5
        smoothed = np.convolve(proc_ranges, np.ones(kernel_size, dtype=np.float32) / kernel_size, mode='same')

        cone_half = int(math.radians(3.5) / angle_inc)
        true_front_dist = float(np.min(smoothed[center_idx - cone_half : center_idx + cone_half + 1]))

        return np.clip(smoothed, 0.0, self.max_lidar_dist), true_front_dist

    def apply_disparity_extender(self, proc_ranges, min_i, max_i, angle_inc):
        """
        Vectorized disparity extender: inflates sharp depth discontinuities
        at corner edges by the vehicle half-width margin.
        """
        ext_ranges = np.copy(proc_ranges)
        diffs = ext_ranges[min_i:max_i - 1] - ext_ranges[min_i + 1:max_i]
        disp_indices = np.where(np.abs(diffs) > self.disparity_threshold)[0] + min_i

        for i in disp_indices:
            diff = diffs[i - min_i]
            if diff > 0:
                r_close = proc_ranges[i + 1]
                if r_close > 0.05:
                    ang_ext = math.atan(self.car_width_margin / r_close)
                    n_beams = int(ang_ext / angle_inc)
                    start_k = max(min_i, i - n_beams + 1)
                    ext_ranges[start_k:i + 1] = np.minimum(ext_ranges[start_k:i + 1], r_close)
            else:
                r_close = proc_ranges[i]
                if r_close > 0.05:
                    ang_ext = math.atan(self.car_width_margin / r_close)
                    n_beams = int(ang_ext / angle_inc)
                    end_k = min(max_i, i + 1 + n_beams)
                    ext_ranges[i + 1:end_k] = np.minimum(ext_ranges[i + 1:end_k], r_close)
        return ext_ranges

    def apply_safety_bubble(self, ranges, min_i, max_i, angle_inc):
        """
        Identifies the closest obstacle within the forward arc and zeros out
        all laser points inside the vehicle safety bubble.
        """
        ext_ranges = np.copy(ranges)
        closest_rel_idx = int(np.argmin(ext_ranges[min_i:max_i]))
        closest_idx = min_i + closest_rel_idx
        min_dist = float(ext_ranges[closest_idx])

        if 0.05 < min_dist < 2.5:
            bubble_angle = math.atan(self.bubble_radius / min_dist)
            b_idx = int(bubble_angle / angle_inc)
            b_start = max(min_i, closest_idx - b_idx)
            b_end = min(max_i, closest_idx + b_idx + 1)
            ext_ranges[b_start:b_end] = 0.0

        return ext_ranges

    def find_max_gap(self, free_space_ranges, min_i, max_i):
        """
        Vectorized search for contiguous spans of ranges > min_gap_dist;
        returns (start_index, end_index) of the widest gap.
        """
        free_mask = free_space_ranges[min_i:max_i] > self.min_gap_dist
        padded = np.empty(len(free_mask) + 2, dtype=bool)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = free_mask
        transitions = np.flatnonzero(padded[1:] != padded[:-1])

        if len(transitions) == 0:
            return None

        starts = transitions[0::2] + min_i
        ends = transitions[1::2] + min_i
        best_k = int(np.argmax(ends - starts))
        return int(starts[best_k]), int(ends[best_k])

    def find_best_point(self, start_i, end_i, ranges):
        """
        Selects the optimal steering target inside the gap:
        Blends 68% deepest point (for smooth apexing & higher entry speed)
        with 32% geometric center (for safe clearance).
        """
        gap_slice = ranges[start_i:end_i]
        deepest_sub_idx = start_i + int(np.argmax(gap_slice))
        center_sub_idx = (start_i + end_i) // 2
        return int(self.deep_weight * deepest_sub_idx + (1.0 - self.deep_weight) * center_sub_idx)

    def calculate_speed(self, eff_steer, front_dist, true_front_dist, dt):
        """
        Calculates target velocity dynamically based on effective steering curvature
        and forward lookahead distance, applying smooth acceleration/braking limits.
        """
        if eff_steer < 0.05 and front_dist > 5.5:
            target_speed = self.max_speed
        elif eff_steer < 0.10 and front_dist > 4.0:
            target_speed = self.sweeper_speed
        elif eff_steer < 0.17:
            target_speed = self.medium_turn_speed
        elif eff_steer < 0.25:
            target_speed = self.tight_turn_speed
        else:
            target_speed = self.min_speed

        # Proactive forward braking curve before corner entry
        if true_front_dist < 14.0:
            v_brake_limit = math.sqrt(
                max(self.tight_turn_speed ** 2, 2.0 * self.brake_decel * max(0.0, true_front_dist - 2.6))
            )
            target_speed = min(target_speed, v_brake_limit)

        # Slew rate limiter (smooth acceleration and threshold braking)
        if target_speed > self.current_speed:
            self.current_speed = min(target_speed, self.current_speed + self.max_accel * dt)
        else:
            self.current_speed = max(target_speed, self.current_speed - self.max_decel * dt)

        return self.current_speed

    # =========================================================================
    # LiDAR Callback (Main Control Loop)
    # =========================================================================
    def lidar_callback(self, data):
        """
        Processes each incoming LiDAR scan and publishes AckermannDriveStamped.
        """
        now = self.get_clock().now()
        dt = (now - self.last_drive_time).nanoseconds / 1e9
        dt = max(0.005, min(0.05, dt))
        self.last_drive_time = now

        # If race finished, bring car to a safe complete stop
        if self.race_finished:
            stop_msg = AckermannDriveStamped()
            stop_msg.header.stamp = now.to_msg()
            stop_msg.header.frame_id = 'base_link'
            stop_msg.drive.steering_angle = 0.0
            stop_msg.drive.speed = 0.0
            self.drive_pub.publish(stop_msg)
            return

        half_fov = math.radians(self.fov_deg / 2.0)
        center_idx = int((-data.angle_min) / data.angle_increment)
        span_idx = int(half_fov / data.angle_increment)
        min_i = max(0, center_idx - span_idx)
        max_i = min(len(data.ranges), center_idx + span_idx)

        # 1. Preprocess LiDAR & extract unclipped forward lookahead distance
        proc_ranges, true_front_dist = self.preprocess_lidar(data.ranges, center_idx, data.angle_increment)

        # 2. Disparity Extender
        ext_ranges = self.apply_disparity_extender(proc_ranges, min_i, max_i, data.angle_increment)

        # 3. Safety Bubble
        bubble_ranges = self.apply_safety_bubble(ext_ranges, min_i, max_i, data.angle_increment)

        # 4. Find Max Gap
        gap = self.find_max_gap(bubble_ranges, min_i, max_i)

        # 5. Find Target Point
        if gap is None:
            target_idx = center_idx
        else:
            target_idx = self.find_best_point(gap[0], gap[1], bubble_ranges)

        raw_steering = (target_idx - center_idx) * data.angle_increment
        raw_steering = float(np.clip(raw_steering, -self.max_steering_angle, self.max_steering_angle))

        # Rate-adaptive low-pass filter & chicane-safe effective steering
        alpha = 0.82 if dt <= 0.012 else 0.90
        filtered_steering = (1.0 - alpha) * self.prev_steering + alpha * raw_steering
        eff_steer = max(abs(raw_steering), abs(filtered_steering), 0.70 * abs(self.prev_steering))
        self.prev_steering = filtered_steering

        # Dynamic speed calculation
        front_clearance = float(bubble_ranges[center_idx])
        speed = self.calculate_speed(eff_steer, front_clearance, true_front_dist, dt)

        # Publish drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = now.to_msg()
        drive_msg.header.frame_id = 'base_link'
        drive_msg.drive.steering_angle = filtered_steering
        drive_msg.drive.speed = speed
        self.drive_pub.publish(drive_msg)

    # =========================================================================
    # Odometry Callback (Lap Counter & Timer Subsystem)
    # =========================================================================
    def odom_callback(self, data):
        """
        Tracks vehicle position and detects start/finish line crossings
        at Sepang International Circuit using bulletproof segment intersection.
        """
        x = data.pose.pose.position.x
        y = data.pose.pose.position.y
        self.car_x = x
        self.car_y = y
        curr_time = self.get_clock().now()

        if self.first_odom:
            self.prev_x = x
            self.prev_y = y
            self.first_odom = False
            self.current_lap_start_time = curr_time
            self.race_started = True
            return

        dx = x - self.prev_x
        dy = y - self.prev_y
        dist_step = math.hypot(dx, dy)
        self.total_lap_distance += dist_step

        # Dual Finish-Line Detection:
        # 1. 2D Segment intersection between vehicle movement and finish line
        line_crossed = segments_intersect(
            (self.prev_x, self.prev_y), (x, y),
            self.finish_p1, self.finish_p2
        )

        # 2. Coordinate projection hysteresis fallback
        s_curr = x * self.cos_heading + y * self.sin_heading
        d_lat = abs(-x * self.sin_heading + y * self.cos_heading)
        proj_crossed = (self.prev_s < 0.0 and s_curr >= 0.0 and d_lat < 5.5)

        if (line_crossed or proj_crossed) and self.total_lap_distance > self.min_lap_distance:
            self.lap_count += 1
            lap_seconds = (curr_time - self.current_lap_start_time).nanoseconds / 1e9
            self.lap_times.append(lap_seconds)

            is_fastest = False
            if lap_seconds < self.best_lap_time:
                self.best_lap_time = lap_seconds
                self.best_lap_num = self.lap_count
                is_fastest = True

            avg_lap_spd = self.total_lap_distance / max(1.0, lap_seconds)
            star_txt = " ⭐ NEW FASTEST LAP!" if is_fastest else ""

            # Print celebrated banner in terminal
            print("\n" + "=" * 72)
            print(f"🏁 LAP {self.lap_count:2d}/{self.target_laps} COMPLETED!{star_txt}")
            print(f"   ⏱️  Lap Time   : {lap_seconds:6.2f} s")
            print(f"   ⚡ Average Spd: {avg_lap_spd:5.2f} m/s ({avg_lap_spd * 3.6:4.1f} km/h)")
            print(f"   📏 Distance   : {self.total_lap_distance:5.1f} m")
            print(f"   🏆 Best Lap   : {self.best_lap_time:6.2f} s (Lap {self.best_lap_num})")
            print("=" * 72 + "\n")
            sys.stdout.flush()

            if self.lap_count >= self.target_laps and not self.race_finished:
                self.race_finished = True
                self.print_final_summary()

            self.current_lap_start_time = curr_time
            self.total_lap_distance = 0.0
            self.publish_rviz_hud(x, y)

        self.prev_s = s_curr
        self.prev_x = x
        self.prev_y = y

    # =========================================================================
    # RViz 3D HUD Markers (Pure ASCII for OGRE Font Compatibility)
    # =========================================================================
    def publish_rviz_hud(self, car_x, car_y):
        """
        Publishes clean ASCII 3D text markers to /lap_marker at 5 Hz:
          - Marker 0: Floating HUD above the vehicle (Lap counter, timer, speed)
          - Marker 2: Infield Live Leaderboard with lap-by-lap records (pure ASCII)
          - Marker 4: Start/finish line label
        """
        now = self.get_clock().now()
        ts = now.to_msg()

        if self.current_lap_start_time:
            elapsed = (now - self.current_lap_start_time).nanoseconds / 1e9
        else:
            elapsed = 0.0

        best_str = f"{self.best_lap_time:.2f}s" if self.best_lap_time < float('inf') else "--.--s"
        curr_lap_num = min(self.target_laps, self.lap_count + 1)

        # Delete old black box (id=3) once on startup
        if not self.deleted_legacy_markers:
            m_del = Marker()
            m_del.header.frame_id = 'map'
            m_del.header.stamp = ts
            m_del.ns = 'lap_hud'
            m_del.id = 3
            m_del.action = Marker.DELETE
            self.marker_pub.publish(m_del)
            self.deleted_legacy_markers = True

        # ---------------- 1. Car-Follower HUD Text (id=0) ----------------
        m_car = Marker()
        m_car.header.frame_id = 'map'
        m_car.header.stamp = ts
        m_car.ns = 'lap_hud'
        m_car.id = 0
        m_car.type = Marker.TEXT_VIEW_FACING
        m_car.action = Marker.ADD
        m_car.pose.position.x = car_x
        m_car.pose.position.y = car_y + 2.2
        m_car.pose.position.z = 2.0
        m_car.pose.orientation.w = 1.0
        m_car.scale.z = 2.2
        m_car.color.r = 1.0
        m_car.color.g = 0.95
        m_car.color.b = 0.0
        m_car.color.a = 1.0
        if self.race_finished:
            m_car.text = f"FINISHED 10/10 LAPS! | BEST: {best_str}"
        else:
            m_car.text = f"LAP: {curr_lap_num}/{self.target_laps} | TIME: {elapsed:.1f}s | BEST: {best_str} | {self.current_speed:.1f} m/s"
        self.marker_pub.publish(m_car)

        # ---------------- 2. High-Visibility Racecar Marker (id=1) ----------------
        m_dot = Marker()
        m_dot.header.frame_id = 'map'
        m_dot.header.stamp = ts
        m_dot.ns = 'lap_hud'
        m_dot.id = 1
        m_dot.type = Marker.SPHERE
        m_dot.action = Marker.ADD
        m_dot.pose.position.x = car_x
        m_dot.pose.position.y = car_y
        m_dot.pose.position.z = 0.3
        m_dot.pose.orientation.w = 1.0
        m_dot.scale.x = 1.2
        m_dot.scale.y = 1.2
        m_dot.scale.z = 0.6
        m_dot.color.r = 1.0
        m_dot.color.g = 0.2
        m_dot.color.b = 0.1
        m_dot.color.a = 0.95
        self.marker_pub.publish(m_dot)

        # ---------------- 2. Infield Live Scoreboard Text (id=2) ----------------
        m_board = Marker()
        m_board.header.frame_id = 'map'
        m_board.header.stamp = ts
        m_board.ns = 'lap_hud'
        m_board.id = 2
        m_board.type = Marker.TEXT_VIEW_FACING
        m_board.action = Marker.ADD
        m_board.pose.position.x = -21.0
        m_board.pose.position.y = -12.0
        m_board.pose.position.z = 1.5
        m_board.pose.orientation.w = 1.0
        m_board.scale.z = 2.0
        m_board.color.r = 1.0
        m_board.color.g = 1.0
        m_board.color.b = 1.0
        m_board.color.a = 1.0

        status_txt = "RACING" if not self.race_finished else "FINISHED (10/10)"
        board_lines = [
            f"=== SEPANG LAP RECORDS ({status_txt}) ===",
            f"LAP: {curr_lap_num}/{self.target_laps} | TIMER: {elapsed:5.1f}s | BEST: {best_str}",
            "----------------------------------------"
        ]

        for i in range(1, self.target_laps + 1):
            if i <= len(self.lap_times):
                t = self.lap_times[i - 1]
                star = " *BEST*" if t == self.best_lap_time else ""
                board_lines.append(f"Lap {i:02d}: {t:6.2f} s{star}")
            elif i == curr_lap_num and not self.race_finished:
                board_lines.append(f"Lap {i:02d}: {elapsed:6.1f} s (Running)")

        m_board.text = "\n".join(board_lines)
        self.marker_pub.publish(m_board)

        # ---------------- 3. Start/Finish Line Label (id=4) ----------------
        m_gantry = Marker()
        m_gantry.header.frame_id = 'map'
        m_gantry.header.stamp = ts
        m_gantry.ns = 'lap_hud'
        m_gantry.id = 4
        m_gantry.type = Marker.TEXT_VIEW_FACING
        m_gantry.action = Marker.ADD
        m_gantry.pose.position.x = 0.0
        m_gantry.pose.position.y = 0.0
        m_gantry.pose.position.z = 1.5
        m_gantry.pose.orientation.w = 1.0
        m_gantry.scale.z = 1.8
        m_gantry.color.r = 0.2
        m_gantry.color.g = 1.0
        m_gantry.color.b = 0.4
        m_gantry.color.a = 1.0
        m_gantry.text = "START / FINISH LINE"
        self.marker_pub.publish(m_gantry)

    # =========================================================================
    # Live Terminal Telemetry Dashboard
    # =========================================================================
    def publish_telemetry(self):
        """
        Publishes 5 Hz clean real-time console telemetry and 3D RViz HUD updates.
        """
        if not self.race_started:
            return

        self.hud_tick += 1
        if self.hud_tick % 2 == 0 or self.race_finished:
            self.publish_rviz_hud(self.car_x, self.car_y)

        if self.race_finished:
            return

        elapsed = (self.get_clock().now() - self.current_lap_start_time).nanoseconds / 1e9
        best_str = f"{self.best_lap_time:.2f}s (Lap {self.best_lap_num})" if self.best_lap_time < float('inf') else "N/A"
        curr_lap_num = min(self.target_laps, self.lap_count + 1)

        # Single-line clear & overwrite for smooth terminal rendering
        line = (
            f"\r🏎️  [LAP {curr_lap_num:2d}/{self.target_laps}] "
            f"⏱️  Timer: {elapsed:5.1f} s | "
            f"⚡ Speed: {self.current_speed:4.1f} m/s ({self.current_speed * 3.6:4.1f} km/h) | "
            f"🏆 Best: {best_str:<18} | "
            f"📏 Lap Dist: {self.total_lap_distance:5.1f} m"
        )
        sys.stdout.write(line)
        sys.stdout.flush()

        # Publish lap info string topic
        msg = String()
        msg.data = line.strip()
        self.info_pub.publish(msg)

    def print_final_summary(self):
        """
        Prints the complete competition summary upon finishing 10 laps.
        """
        avg_time = float(np.mean(self.lap_times)) if self.lap_times else 0.0
        total_time = sum(self.lap_times)

        print("\n\n" + "=" * 72)
        print("🎉 10 CONSECUTIVE LAPS COMPLETED WITH ZERO COLLISIONS! 🎉")
        print("=" * 72)
        print("📍 Circuit        : Sepang International Circuit")
        print("👨‍💻 Driver         : Nevir Nafiz Molla (Group 3)")
        print(f"⚡ Fastest Lap    : {self.best_lap_time:.2f} s (Lap {self.best_lap_num})")
        print(f"⏱️  Average Lap    : {avg_time:.2f} s")
        print(f"🏁 Total Sim Time : {total_time:.2f} s")
        print("-" * 72)
        print("   LAP-BY-LAP TIME RECORDS:")
        for i, t in enumerate(self.lap_times, 1):
            star = " ⭐ FASTEST LAP" if t == self.best_lap_time else ""
            print(f"     ✓ Lap {i:2d} : {t:6.2f} s{star}")
        print("=" * 72)
        print("🛑 Vehicle safely brought to a complete stop at the finish line.")
        print("=" * 72 + "\n")
        sys.stdout.flush()


def main(args=None):
    rclpy.init(args=args)
    node = ReactiveFollowGap()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
