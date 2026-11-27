# MIT License

# Copyright (c) 2020 Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from geometry_msgs.msg import Twist
from geometry_msgs.msg import TransformStamped
from geometry_msgs.msg import Transform
from geometry_msgs.msg import Point
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

import os
import time
import math
from array import array
import gym
import numpy as np
from transforms3d import euler


class BuiltinFTGDriver:
    """
    Smooth, collision-free Follow-the-Gap autonomous driver for the 4 lead cars
    on Sepang International Circuit (with 5 geometric obstacles).
    Includes adaptive inter-vehicle spacing guard so cars never collide.
    """
    def __init__(self, max_speed=16.5):
        self.bubble_radius = 0.48
        self.max_lidar_dist = 18.0
        self.fov_deg = 142.0
        self.min_gap_dist = 1.10
        self.disparity_threshold = 0.28
        self.car_width_margin = 0.45
        self.deep_weight = 0.87
        self.gap_power = 12.0

        self.current_speed = 0.0
        self.prev_steer = 0.0
        self.max_speed = max_speed
        self.sweeper_speed = 11.8
        self.medium_turn_speed = 8.4
        self.tight_turn_speed = 5.8
        self.min_speed = 4.8
        self.brake_floor = 5.0
        self.brake_decel = 6.20
        self.brake_margin = 2.55
        self.max_accel = 13.5
        self.max_decel = 13.0
        self.dt = 0.01

    def compute_control(self, raw_ranges, angle_min, angle_inc):
        ranges = np.asarray(raw_ranges, dtype=np.float32)
        ranges = np.nan_to_num(ranges, nan=0.0, posinf=30.0, neginf=0.0)

        half_fov = np.radians(self.fov_deg / 2.0)
        center_idx = int((-angle_min) / angle_inc)
        span_idx = int(half_fov / angle_inc)
        min_i = max(0, center_idx - span_idx)
        max_i = min(len(ranges), center_idx + span_idx)

        kernel_size = 5
        smoothed = np.convolve(ranges, np.ones(kernel_size, dtype=np.float32) / kernel_size, mode='same')

        cone_half = int(np.radians(3.8) / angle_inc)
        nose_dist = float(np.min(smoothed[center_idx - cone_half : center_idx + cone_half + 1]))

        proc_ranges = np.clip(smoothed, 0.0, self.max_lidar_dist)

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

        closest_idx = min_i + int(np.argmin(ext_ranges[min_i:max_i]))
        min_dist = float(ext_ranges[closest_idx])
        if 0.05 < min_dist < 2.5:
            bubble_angle = math.atan(self.bubble_radius / min_dist)
            b_idx = int(bubble_angle / angle_inc)
            b_start = max(min_i, closest_idx - b_idx)
            b_end = min(max_i, closest_idx + b_idx + 1)
            ext_ranges[b_start:b_end] = 0.0

        free_mask = ext_ranges[min_i:max_i] > self.min_gap_dist
        padded = np.empty(len(free_mask) + 2, dtype=bool)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = free_mask
        transitions = np.flatnonzero(padded[1:] != padded[:-1])

        if len(transitions) == 0:
            target_idx = center_idx
        else:
            starts = transitions[0::2] + min_i
            ends = transitions[1::2] + min_i
            best_k = int(np.argmax(ends - starts))
            g_start, g_end = int(starts[best_k]), int(ends[best_k])
            gap_slice = ext_ranges[g_start:g_end]
            idxs = np.arange(g_start, g_end, dtype=np.float64)
            weights = np.where(gap_slice > self.min_gap_dist, gap_slice, 0.0) ** self.gap_power
            weight_sum = float(np.sum(weights))
            center = (g_start + g_end) // 2
            deepest = int(np.sum(idxs * weights) / weight_sum) if weight_sum > 1e-6 else center
            target_idx = int(self.deep_weight * deepest + (1.0 - self.deep_weight) * center)

        raw_steer = (target_idx - center_idx) * angle_inc
        raw_steer = float(np.clip(raw_steer, -0.4189, 0.4189))

        alpha = 0.90
        steer = (1.0 - alpha) * self.prev_steer + alpha * raw_steer
        eff_steer = max(abs(raw_steer), abs(steer), 0.50 * abs(self.prev_steer))
        self.prev_steer = steer

        front_dist = float(ext_ranges[center_idx])
        if eff_steer < 0.055 and front_dist > 5.0:
            target_speed = self.max_speed
        elif eff_steer < 0.105 and front_dist > 3.8:
            target_speed = self.sweeper_speed
        elif eff_steer < 0.175:
            target_speed = self.medium_turn_speed
        elif eff_steer < 0.255:
            target_speed = self.tight_turn_speed
        else:
            target_speed = self.min_speed

        t_lo = max(0, target_idx - cone_half)
        t_hi = min(len(smoothed), target_idx + cone_half + 1)
        target_dist = float(np.min(smoothed[t_lo:t_hi]))
        look_dist = nose_dist if nose_dist < 2.2 else max(nose_dist, 0.40 * target_dist + 0.60 * nose_dist)

        if look_dist < 26.0:
            v_brake_limit = math.sqrt(
                max(self.brake_floor ** 2, 2.0 * self.brake_decel * max(0.0, look_dist - self.brake_margin))
            )
            target_speed = min(target_speed, v_brake_limit)

        if nose_dist < 4.0:
            v_nose_guard = math.sqrt(
                max(self.min_speed ** 2, 2.0 * 7.5 * max(0.0, nose_dist - 1.4))
            )
            target_speed = min(target_speed, v_nose_guard)

        if target_speed > self.current_speed:
            self.current_speed = min(target_speed, self.current_speed + self.max_accel * self.dt)
        else:
            self.current_speed = max(target_speed, self.current_speed - self.max_decel * self.dt)

        return steer, self.current_speed


class GymBridge(Node):
    def __init__(self):
        super().__init__('gym_bridge')

        self.declare_parameter('ego_namespace', 'ego_racecar')
        self.declare_parameter('ego_odom_topic', 'odom')
        self.declare_parameter('ego_opp_odom_topic', 'opp_odom')
        self.declare_parameter('ego_scan_topic', 'scan')
        self.declare_parameter('ego_drive_topic', 'drive')

        self.declare_parameter('opp_namespace', 'opp_racecar')
        self.declare_parameter('opp_odom_topic', 'odom')
        self.declare_parameter('opp_ego_odom_topic', 'opp_odom')
        self.declare_parameter('opp_scan_topic', 'opp_scan')
        self.declare_parameter('opp_drive_topic', 'opp_drive')

        self.declare_parameter('scan_distance_to_base_link', 0.0)
        self.declare_parameter('scan_fov', 4.7)
        self.declare_parameter('scan_beams', 1080)

        self.declare_parameter('map_path', '')
        self.declare_parameter('map_img_ext', '.png')

        self.declare_parameter('num_agent', 5)

        self.declare_parameter('sx', 0.0)
        self.declare_parameter('sy', 0.0)
        self.declare_parameter('stheta', -3.05692)

        # Up to 4 additional cars ahead spaced 5m apart
        default_opp_poses = [
            (-4.9821, -0.4229, -3.05692),
            (-9.9642, -0.8457, -3.05692),
            (-14.9463, -1.2686, -3.05692),
            (-19.9283, -1.6914, -3.05692),
        ]
        for idx in range(1, 5):
            dx, dy, dth = default_opp_poses[idx - 1]
            self.declare_parameter(f'sx{idx}', dx)
            self.declare_parameter(f'sy{idx}', dy)
            self.declare_parameter(f'stheta{idx}', dth)

        self.declare_parameter('kb_teleop', False)

        self.num_agents = int(self.get_parameter('num_agent').value)
        if self.num_agents < 1 or self.num_agents > 10:
            raise ValueError('num_agent should be between 1 and 10.')

        map_p = self.get_parameter('map_path').value
        map_ext = self.get_parameter('map_img_ext').value
        if not os.path.exists(map_p + map_ext):
            from ament_index_python.packages import get_package_share_directory
            fallback_p = os.path.join(get_package_share_directory('f1tenth_gym_ros'), 'maps', os.path.basename(map_p))
            if os.path.exists(fallback_p + map_ext):
                map_p = fallback_p

        try:
            self.env = gym.make('f110_gym:f110-v0',
                                map=map_p,
                                map_ext=map_ext,
                                num_agents=self.num_agents,
                                disable_env_checker=True).unwrapped
        except TypeError:
            self.env = gym.make('f110_gym:f110-v0',
                                map=map_p,
                                map_ext=map_ext,
                                num_agents=self.num_agents).unwrapped

        sx = float(self.get_parameter('sx').value)
        sy = float(self.get_parameter('sy').value)
        stheta = float(self.get_parameter('stheta').value)

        self.start_poses = [[sx, sy, stheta]]
        for idx in range(1, self.num_agents):
            ox = float(self.get_parameter(f'sx{idx}').value)
            oy = float(self.get_parameter(f'sy{idx}').value)
            oth = float(self.get_parameter(f'stheta{idx}').value)
            self.start_poses.append([ox, oy, oth])

        self.ego_pose = [sx, sy, stheta]
        self.ego_speed = [0.0, 0.0, 0.0]
        self.ego_requested_speed = 0.0
        self.ego_steer = 0.0
        self.ego_collision = False

        ego_scan_topic = self.get_parameter('ego_scan_topic').value
        ego_drive_topic = self.get_parameter('ego_drive_topic').value
        scan_fov = float(self.get_parameter('scan_fov').value)
        scan_beams = int(self.get_parameter('scan_beams').value)
        self.angle_min = -scan_fov / 2.0
        self.angle_max = scan_fov / 2.0
        self.angle_inc = scan_fov / scan_beams
        self.ego_namespace = self.get_parameter('ego_namespace').value
        ego_odom_topic = self.ego_namespace + '/' + self.get_parameter('ego_odom_topic').value
        self.scan_distance_to_base_link = float(self.get_parameter('scan_distance_to_base_link').value)

        base_opp_ns = self.get_parameter('opp_namespace').value
        self.opp_namespaces = [
            base_opp_ns if i == 1 else f'{base_opp_ns}{i}'
            for i in range(1, self.num_agents)
        ]
        self.opp_poses = [list(p) for p in self.start_poses[1:]]
        self.opp_speeds = [[0.0, 0.0, 0.0] for _ in range(self.num_agents - 1)]
        self.opp_steers = [0.0 for _ in range(self.num_agents - 1)]
        self.opp_req_speeds = [0.0 for _ in range(self.num_agents - 1)]
        self.opp_drivers = [BuiltinFTGDriver(max_speed=16.5) for _ in range(self.num_agents - 1)]

        self.obs, _, self.done, _ = self.env.reset(np.array(self.start_poses, dtype=np.float64))
        self.ego_scan = array('f', self.obs['scans'][0].astype(np.float32).tobytes())
        self.opp_scans = [
            array('f', self.obs['scans'][i].astype(np.float32).tobytes())
            for i in range(1, self.num_agents)
        ]

        self.last_sim_wall_time = None
        self.sim_time_debt = 0.0

        # sim physical step timer (100 Hz)
        self.drive_timer = self.create_timer(0.01, self.drive_timer_callback)
        # topic publishing timer (50 Hz standard sensor rate)
        self.timer = self.create_timer(0.02, self.timer_callback)

        self.br = TransformBroadcaster(self)

        # publishers
        self.ego_scan_pub = self.create_publisher(LaserScan, ego_scan_topic, 10)
        self.ego_odom_pub = self.create_publisher(Odometry, ego_odom_topic, 10)
        self.ego_drive_published = False

        self.opp_odom_pubs = []
        for ns in self.opp_namespaces:
            self.opp_odom_pubs.append(
                self.create_publisher(Odometry, f'{ns}/odom', 10)
            )

        # subscribers
        self.ego_drive_sub = self.create_subscription(
            AckermannDriveStamped,
            ego_drive_topic,
            self.drive_callback,
            10)
        self.ego_reset_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/initialpose',
            self.ego_reset_callback,
            10)

        if self.get_parameter('kb_teleop').value:
            self.teleop_sub = self.create_subscription(
                Twist,
                '/cmd_vel',
                self.teleop_callback,
                10)

    def drive_callback(self, drive_msg):
        self.ego_requested_speed = drive_msg.drive.speed
        self.ego_steer = drive_msg.drive.steering_angle
        self.ego_drive_published = True

    def ego_reset_callback(self, pose_msg):
        rx = pose_msg.pose.pose.position.x
        ry = pose_msg.pose.pose.position.y
        rqx = pose_msg.pose.pose.orientation.x
        rqy = pose_msg.pose.pose.orientation.y
        rqz = pose_msg.pose.pose.orientation.z
        rqw = pose_msg.pose.pose.orientation.w
        _, _, rtheta = euler.quat2euler([rqw, rqx, rqy, rqz], axes='sxyz')
        reset_poses = [[rx, ry, rtheta]] + [list(p) for p in self.opp_poses]
        self.obs, _, self.done, _ = self.env.reset(np.array(reset_poses, dtype=np.float64))
        self._update_sim_state()

    def teleop_callback(self, twist_msg):
        if not self.ego_drive_published:
            self.ego_drive_published = True
        self.ego_requested_speed = twist_msg.linear.x
        if twist_msg.angular.z > 0.0:
            self.ego_steer = 0.3
        elif twist_msg.angular.z < 0.0:
            self.ego_steer = -0.3
        else:
            self.ego_steer = 0.0

    def _compute_safe_multi_agent_actions(self):
        actions = np.zeros((self.num_agents, 2), dtype=np.float64)

        # Ego car action with proactive inter-vehicle spacing guard
        ego_sp = self.ego_requested_speed
        px0, py0, pth0 = self.obs['poses_x'][0], self.obs['poses_y'][0], self.obs['poses_theta'][0]
        pc0, ps0 = math.cos(pth0), math.sin(pth0)
        for j in range(1, self.num_agents):
            dx = self.obs['poses_x'][j] - px0
            dy = self.obs['poses_y'][j] - py0
            fwd = dx * pc0 + dy * ps0
            lat = abs(-dx * ps0 + dy * pc0)
            if 0.0 < fwd < 4.5 and lat < 0.75:
                safe_v = self.obs['linear_vels_x'][j] * max(0.4, (fwd - 1.5) / 3.0)
                ego_sp = min(ego_sp, max(3.0, safe_v))
        actions[0, 0] = self.ego_steer
        actions[0, 1] = ego_sp

        # Autonomous lead cars (1..num_agents-1)
        for i in range(1, self.num_agents):
            driver = self.opp_drivers[i - 1]
            st, sp = driver.compute_control(self.obs['scans'][i], self.angle_min, self.angle_inc)
            px, py, pth = self.obs['poses_x'][i], self.obs['poses_y'][i], self.obs['poses_theta'][i]
            pc, ps = math.cos(pth), math.sin(pth)
            for j in range(self.num_agents):
                if j == i:
                    continue
                dx = self.obs['poses_x'][j] - px
                dy = self.obs['poses_y'][j] - py
                fwd = dx * pc + dy * ps
                lat = abs(-dx * ps + dy * pc)
                if 0.0 < fwd < 6.5 and lat < 1.2:
                    safe_v = self.obs['linear_vels_x'][j] * max(0.3, (fwd - 2.0) / 4.5)
                    sp = min(sp, max(2.5, safe_v))
                    driver.current_speed = sp
            self.opp_steers[i - 1] = st
            self.opp_req_speeds[i - 1] = sp
            actions[i, 0] = st
            actions[i, 1] = sp

        return actions

    def drive_timer_callback(self):
        if self.obs.get('collisions', [0])[0]:
            self.ego_requested_speed = 0.0
            self.ego_steer = 0.0

        now_wall = time.perf_counter()
        if not self.ego_drive_published:
            self.last_sim_wall_time = now_wall
            self.sim_time_debt = 0.0
            return

        if self.last_sim_wall_time is None:
            self.last_sim_wall_time = now_wall
            steps_to_run = 1
        else:
            dt_wall = min(0.05, max(0.0, now_wall - self.last_sim_wall_time))
            self.last_sim_wall_time = now_wall
            self.sim_time_debt += dt_wall
            steps_to_run = int(self.sim_time_debt / 0.01)
            if steps_to_run < 1:
                steps_to_run = 1
            elif steps_to_run > 2:
                steps_to_run = 2
            self.sim_time_debt = max(0.0, self.sim_time_debt - steps_to_run * 0.01)

        for _ in range(steps_to_run):
            if self.obs.get('collisions', [0])[0]:
                self.ego_requested_speed = 0.0
                self.ego_steer = 0.0
            actions = self._compute_safe_multi_agent_actions()
            self.obs, _, self.done, _ = self.env.step(actions)
        self._update_sim_state()

    def timer_callback(self):
        ts = self.get_clock().now().to_msg()

        scan = LaserScan()
        scan.header.stamp = ts
        scan.header.frame_id = self.ego_namespace + '/laser'
        scan.angle_min = self.angle_min
        scan.angle_max = self.angle_max
        scan.angle_increment = self.angle_inc
        scan.range_min = 0.
        scan.range_max = 30.
        scan.ranges = self.ego_scan
        self.ego_scan_pub.publish(scan)

        self._publish_odom(ts)
        self._publish_transforms(ts)
        self._publish_laser_transforms(ts)
        self._publish_wheel_transforms(ts)

    def _update_sim_state(self):
        self.ego_scan = array('f', self.obs['scans'][0].astype(np.float32).tobytes())
        self.ego_pose[0] = float(self.obs['poses_x'][0])
        self.ego_pose[1] = float(self.obs['poses_y'][0])
        self.ego_pose[2] = float(self.obs['poses_theta'][0])
        self.ego_speed[0] = float(self.obs['linear_vels_x'][0])
        self.ego_speed[1] = float(self.obs['linear_vels_y'][0])
        self.ego_speed[2] = float(self.obs['ang_vels_z'][0])

        for i in range(1, self.num_agents):
            idx = i - 1
            self.opp_poses[idx][0] = float(self.obs['poses_x'][i])
            self.opp_poses[idx][1] = float(self.obs['poses_y'][i])
            self.opp_poses[idx][2] = float(self.obs['poses_theta'][i])
            self.opp_speeds[idx][0] = float(self.obs['linear_vels_x'][i])
            self.opp_speeds[idx][1] = float(self.obs['linear_vels_y'][i])
            self.opp_speeds[idx][2] = float(self.obs['ang_vels_z'][i])

    def _publish_odom(self, ts):
        ego_odom = Odometry()
        ego_odom.header.stamp = ts
        ego_odom.header.frame_id = 'map'
        ego_odom.child_frame_id = self.ego_namespace + '/base_link'
        ego_odom.pose.pose.position.x = self.ego_pose[0]
        ego_odom.pose.pose.position.y = self.ego_pose[1]
        ego_quat = euler.euler2quat(0., 0., self.ego_pose[2], axes='sxyz')
        ego_odom.pose.pose.orientation.x = ego_quat[1]
        ego_odom.pose.pose.orientation.y = ego_quat[2]
        ego_odom.pose.pose.orientation.z = ego_quat[3]
        ego_odom.pose.pose.orientation.w = ego_quat[0]
        ego_odom.twist.twist.linear.x = self.ego_speed[0]
        ego_odom.twist.twist.linear.y = self.ego_speed[1]
        ego_odom.twist.twist.angular.z = self.ego_speed[2]
        self.ego_odom_pub.publish(ego_odom)

        for idx, ns in enumerate(self.opp_namespaces):
            opp_pose = self.opp_poses[idx]
            opp_speed = self.opp_speeds[idx]
            opp_odom = Odometry()
            opp_odom.header.stamp = ts
            opp_odom.header.frame_id = 'map'
            opp_odom.child_frame_id = ns + '/base_link'
            opp_odom.pose.pose.position.x = opp_pose[0]
            opp_odom.pose.pose.position.y = opp_pose[1]
            opp_quat = euler.euler2quat(0., 0., opp_pose[2], axes='sxyz')
            opp_odom.pose.pose.orientation.x = opp_quat[1]
            opp_odom.pose.pose.orientation.y = opp_quat[2]
            opp_odom.pose.pose.orientation.z = opp_quat[3]
            opp_odom.pose.pose.orientation.w = opp_quat[0]
            opp_odom.twist.twist.linear.x = opp_speed[0]
            opp_odom.twist.twist.linear.y = opp_speed[1]
            opp_odom.twist.twist.angular.z = opp_speed[2]
            self.opp_odom_pubs[idx].publish(opp_odom)

    def _publish_transforms(self, ts):
        ego_t = Transform()
        ego_t.translation.x = self.ego_pose[0]
        ego_t.translation.y = self.ego_pose[1]
        ego_t.translation.z = 0.0
        ego_quat = euler.euler2quat(0.0, 0.0, self.ego_pose[2], axes='sxyz')
        ego_t.rotation.x = ego_quat[1]
        ego_t.rotation.y = ego_quat[2]
        ego_t.rotation.z = ego_quat[3]
        ego_t.rotation.w = ego_quat[0]

        ego_ts = TransformStamped()
        ego_ts.transform = ego_t
        ego_ts.header.stamp = ts
        ego_ts.header.frame_id = 'map'
        ego_ts.child_frame_id = self.ego_namespace + '/base_link'
        self.br.sendTransform(ego_ts)

        for idx, ns in enumerate(self.opp_namespaces):
            opp_pose = self.opp_poses[idx]
            opp_t = Transform()
            opp_t.translation.x = opp_pose[0]
            opp_t.translation.y = opp_pose[1]
            opp_t.translation.z = 0.0
            opp_quat = euler.euler2quat(0.0, 0.0, opp_pose[2], axes='sxyz')
            opp_t.rotation.x = opp_quat[1]
            opp_t.rotation.y = opp_quat[2]
            opp_t.rotation.z = opp_quat[3]
            opp_t.rotation.w = opp_quat[0]

            opp_ts = TransformStamped()
            opp_ts.transform = opp_t
            opp_ts.header.stamp = ts
            opp_ts.header.frame_id = 'map'
            opp_ts.child_frame_id = ns + '/base_link'
            self.br.sendTransform(opp_ts)

    def _publish_wheel_transforms(self, ts):
        ego_wheel_ts = TransformStamped()
        ego_wheel_quat = euler.euler2quat(0., 0., self.ego_steer, axes='sxyz')
        ego_wheel_ts.transform.rotation.x = ego_wheel_quat[1]
        ego_wheel_ts.transform.rotation.y = ego_wheel_quat[2]
        ego_wheel_ts.transform.rotation.z = ego_wheel_quat[3]
        ego_wheel_ts.transform.rotation.w = ego_wheel_quat[0]
        ego_wheel_ts.header.stamp = ts
        ego_wheel_ts.header.frame_id = self.ego_namespace + '/front_left_hinge'
        ego_wheel_ts.child_frame_id = self.ego_namespace + '/front_left_wheel'
        self.br.sendTransform(ego_wheel_ts)
        ego_wheel_ts.header.frame_id = self.ego_namespace + '/front_right_hinge'
        ego_wheel_ts.child_frame_id = self.ego_namespace + '/front_right_wheel'
        self.br.sendTransform(ego_wheel_ts)

        for idx, ns in enumerate(self.opp_namespaces):
            opp_wheel_ts = TransformStamped()
            opp_wheel_quat = euler.euler2quat(0., 0., self.opp_steers[idx], axes='sxyz')
            opp_wheel_ts.transform.rotation.x = opp_wheel_quat[1]
            opp_wheel_ts.transform.rotation.y = opp_wheel_quat[2]
            opp_wheel_ts.transform.rotation.z = opp_wheel_quat[3]
            opp_wheel_ts.transform.rotation.w = opp_wheel_quat[0]
            opp_wheel_ts.header.stamp = ts
            opp_wheel_ts.header.frame_id = ns + '/front_left_hinge'
            opp_wheel_ts.child_frame_id = ns + '/front_left_wheel'
            self.br.sendTransform(opp_wheel_ts)
            opp_wheel_ts.header.frame_id = ns + '/front_right_hinge'
            opp_wheel_ts.child_frame_id = ns + '/front_right_wheel'
            self.br.sendTransform(opp_wheel_ts)

    def _publish_laser_transforms(self, ts):
        ego_scan_ts = TransformStamped()
        ego_scan_ts.transform.translation.x = self.scan_distance_to_base_link
        ego_scan_ts.transform.rotation.w = 1.
        ego_scan_ts.header.stamp = ts
        ego_scan_ts.header.frame_id = self.ego_namespace + '/base_link'
        ego_scan_ts.child_frame_id = self.ego_namespace + '/laser'
        self.br.sendTransform(ego_scan_ts)

        for ns in self.opp_namespaces:
            opp_scan_ts = TransformStamped()
            opp_scan_ts.transform.translation.x = self.scan_distance_to_base_link
            opp_scan_ts.transform.rotation.w = 1.
            opp_scan_ts.header.stamp = ts
            opp_scan_ts.header.frame_id = ns + '/base_link'
            opp_scan_ts.child_frame_id = ns + '/laser'
            self.br.sendTransform(opp_scan_ts)


def main(args=None):
    rclpy.init(args=args)
    gym_bridge = GymBridge()
    rclpy.spin(gym_bridge)


if __name__ == '__main__':
    main()
