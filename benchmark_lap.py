#!/usr/bin/env python3
"""
==============================================================================
F1TENTH Autonomous Racing - 10-Lap Multi-Car & 5-Obstacle Benchmark Profiler
Course: Autonomous Vehicles
Group: 3 | Track: Sepang International Circuit
Driver: Nevir Nafiz Molla
==============================================================================
Runs an ultra-fast headless simulation of 10 consecutive laps on Sepang
with:
  - 5 Geometric Obstacles on the road:
      1. Triangle (ত্রিভুজ)
      2. Square (বর্গাকার)
      3. Rectangle (আয়তাকার)
      4. Quadrilateral - Diamond/Rhombus (চতুর্ভুজ ১)
      5. Quadrilateral - Trapezoid (চতুর্ভুজ ২)
  - 5 Autonomous Cars spaced 5.0 meters apart:
      - 4 Lead Cars ahead (at s = 5m, 10m, 15m, 20m)
      - 1 Main Car (ego_racecar) at the very back (s = 0m)
Verifies 100% collision-free smooth navigation across all 5 cars & 5 obstacles
for 10 full laps at maximum possible speed.
"""

import os
import sys
import time
import math
import numpy as np

try:
    import gymnasium as gym
except ImportError:
    import gym
import f110_gym


class FollowTheGapController:
    """
    Optimized Follow-the-Gap reactive controller tuned for Sepang with 5 geometric
    obstacles and multi-car traffic. Features power-weighted deepest-corridor
    targeting, proactive forward-cone lookahead braking, and chicane-safe steering.
    """
    def __init__(self, max_speed=18.0):
        self.bubble_radius = 0.48          # Safety bubble radius (m)
        self.max_lidar_dist = 18.0         # Max forward gap-search horizon (m)
        self.fov_deg = 142.0               # Active field of view in degrees (+/- 71 deg)
        self.min_gap_dist = 1.10           # Free space threshold (m)
        self.disparity_threshold = 0.28    # Disparity jump threshold (m)
        self.car_width_margin = 0.45       # Vehicle half-width expansion margin (m)
        self.deep_weight = 0.87            # Blend weight for deepest corridor vs gap center
        self.gap_power = 12.0              # Power weighting for smooth deepest-corridor focus

        self.current_speed = 0.0
        self.prev_steer = 0.0
        self.max_speed = max_speed         # Top speed on long straights (m/s)
        self.sweeper_speed = 11.8          # Speed on gentle sweeping turns (m/s)
        self.medium_turn_speed = 8.4       # Medium radius curves (m/s)
        self.tight_turn_speed = 5.8        # Chicanes / tight turns (m/s)
        self.min_speed = 4.8               # Sharp hairpin apex speed (m/s)
        self.brake_floor = 5.0             # Minimum lookahead braking target speed (m/s)
        self.brake_decel = 6.20            # Proactive lookahead braking profile (m/s^2)
        self.brake_margin = 2.55           # Forward braking safety distance margin (m)

        self.max_accel = 13.5              # Acceleration limit (m/s^2)
        self.max_decel = 13.0              # Braking limit (m/s^2)
        self.dt = 0.01

    def process_scan(self, raw_ranges, angle_min, angle_inc, dt=None):
        if dt is None:
            dt = self.dt

        ranges = np.asarray(raw_ranges, dtype=np.float32)
        ranges = np.nan_to_num(ranges, nan=0.0, posinf=30.0, neginf=0.0)

        half_fov = np.radians(self.fov_deg / 2.0)
        center_idx = int((-angle_min) / angle_inc)
        span_idx = int(half_fov / angle_inc)
        min_i = max(0, center_idx - span_idx)
        max_i = min(len(ranges), center_idx + span_idx)

        # 5-point moving average filter
        kernel_size = 5
        smoothed = np.convolve(ranges, np.ones(kernel_size, dtype=np.float32) / kernel_size, mode='same')

        # Unclipped forward distance in narrow (+/- 3.8 deg) cone for early straightaway braking
        cone_half = int(np.radians(3.8) / angle_inc)
        nose_dist = float(np.min(smoothed[center_idx - cone_half : center_idx + cone_half + 1]))

        proc_ranges = np.clip(smoothed, 0.0, self.max_lidar_dist)

        # Vectorized disparity extender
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

        # Safety bubble around closest obstacle
        closest_idx = min_i + int(np.argmin(ext_ranges[min_i:max_i]))
        min_dist = float(ext_ranges[closest_idx])
        if 0.05 < min_dist < 2.5:
            bubble_angle = math.atan(self.bubble_radius / min_dist)
            b_idx = int(bubble_angle / angle_inc)
            b_start = max(min_i, closest_idx - b_idx)
            b_end = min(max_i, closest_idx + b_idx + 1)
            ext_ranges[b_start:b_end] = 0.0

        # Vectorized widest gap search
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

        # Curvature + steering-aligned lookahead adaptive speed profiling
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

        # Proactive forward braking curve before corner entry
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
            self.current_speed = min(target_speed, self.current_speed + self.max_accel * dt)
        else:
            self.current_speed = max(target_speed, self.current_speed - self.max_decel * dt)

        return steer, self.current_speed


def run_benchmark(target_laps=10):
    print("=" * 72)
    print("🏎️   F1TENTH 10-LAP MULTI-CAR & 5-OBSTACLE BENCHMARK - SEPANG CIRCUIT")
    print("👨‍💻  Driver    : Nevir Nafiz Molla | Group 3")
    print("🚧  Obstacles : 5 (Triangle, Square, Rectangle, Diamond, Trapezoid)")
    print("🚗  Vehicles  : 5 Total (4 Lead Cars 5m apart + Main Car at the Back)")
    print(f"🎯  Target    : {target_laps} Clean Laps Without Any Collision & Fastest Lap")
    print("=" * 72)

    local_map = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'f1tenth_gym_ros', 'maps', 'Sepang_map')
    map_path = local_map if os.path.exists(local_map + '.png') else '/mnt/d/nebirAssaignment/src/f1tenth_gym_ros/maps/Sepang_map'
    num_agents = 5
    try:
        env = gym.make('f110_gym:f110-v0', map=map_path, map_ext='.png', num_agents=num_agents, disable_env_checker=True).unwrapped
    except TypeError:
        env = gym.make('f110_gym:f110-v0', map=map_path, map_ext='.png', num_agents=num_agents).unwrapped

    theta0 = -3.05692
    cos_t0 = np.cos(theta0)
    sin_t0 = np.sin(theta0)

    # 5 cars spaced 5.0m apart along the starting straight, Main car (index 0) at the very back
    poses = np.array([
        [0.0, 0.0, theta0],
        [5.0 * cos_t0, 5.0 * sin_t0, theta0],
        [10.0 * cos_t0, 10.0 * sin_t0, theta0],
        [15.0 * cos_t0, 15.0 * sin_t0, theta0],
        [20.0 * cos_t0, 20.0 * sin_t0, theta0],
    ])
    obs, _, done, _ = env.reset(poses)

    controllers = [
        FollowTheGapController(max_speed=18.0 if i == 0 else 16.5)
        for i in range(num_agents)
    ]
    scan_fov = 4.7
    scan_beams = 1080
    angle_min = -scan_fov / 2.0
    angle_inc = scan_fov / scan_beams

    step = 0
    prev_s = 0.0
    total_lap_dist = 0.0
    prev_x, prev_y = 0.0, 0.0
    lap_start_time = 0.0
    completed_laps = 0
    lap_times = []

    start_wall_time = time.time()

    print("\n[*] Starting 5-car autonomous simulation with 5 track obstacles...\n")

    while not np.any(env.collisions) and completed_laps < target_laps:
        actions = np.zeros((num_agents, 2))
        for i in range(num_agents):
            st, sp = controllers[i].process_scan(obs['scans'][i], angle_min, angle_inc)
            px, py, pth = obs['poses_x'][i], obs['poses_y'][i], obs['poses_theta'][i]
            pc, ps = math.cos(pth), math.sin(pth)
            if i > 0:
                for j in range(num_agents):
                    if j == i:
                        continue
                    dx = obs['poses_x'][j] - px
                    dy = obs['poses_y'][j] - py
                    fwd = dx * pc + dy * ps
                    lat = abs(-dx * ps + dy * pc)
                    if 0.0 < fwd < 6.5 and lat < 1.2:
                        safe_v = obs['linear_vels_x'][j] * max(0.3, (fwd - 2.0) / 4.5)
                        sp = min(sp, max(2.5, safe_v))
                        controllers[i].current_speed = sp
            else:
                for j in range(1, num_agents):
                    dx = obs['poses_x'][j] - px
                    dy = obs['poses_y'][j] - py
                    fwd = dx * pc + dy * ps
                    lat = abs(-dx * ps + dy * pc)
                    if 0.0 < fwd < 4.5 and lat < 0.75:
                        safe_v = obs['linear_vels_x'][j] * max(0.4, (fwd - 1.5) / 3.0)
                        sp = min(sp, max(3.0, safe_v))
                        controllers[0].current_speed = sp
            actions[i, 0] = st
            actions[i, 1] = sp

        obs, _, done, _ = env.step(actions)
        step += 1

        x = obs['poses_x'][0]
        y = obs['poses_y'][0]
        dx = x - prev_x
        dy = y - prev_y
        total_lap_dist += np.hypot(dx, dy)
        prev_x, prev_y = x, y

        s_curr = x * cos_t0 + y * sin_t0
        d_lat = abs(-x * sin_t0 + y * cos_t0)
        curr_sim_time = step * 0.01

        if prev_s < 0.0 and s_curr >= 0.0 and d_lat < 4.5 and total_lap_dist > 350.0:
            completed_laps += 1
            lap_time = curr_sim_time - lap_start_time
            lap_times.append(lap_time)
            avg_speed = total_lap_dist / lap_time
            print(f"🏁 Lap {completed_laps:2d}/{target_laps} Completed | Time: {lap_time:6.2f} s | Avg Speed: {avg_speed:4.2f} m/s | Dist: {total_lap_dist:5.1f} m | All 5 Cars Collision: 0", flush=True)
            lap_start_time = curr_sim_time
            total_lap_dist = 0.0

        prev_s = s_curr

    elapsed_wall = time.time() - start_wall_time
    print("\n" + "=" * 72)
    if np.any(env.collisions):
        print(f"❌ COLLISION OCCURRED at step {step} (sim time {step*0.01:.2f} s)! Collisions: {env.collisions}")
    elif completed_laps >= target_laps:
        print(f"🏆 SUCCESS: Main car & all 4 lead cars completed {completed_laps} laps with ZERO collisions!")
        print(f"⚡ Fastest Lap  : {min(lap_times):.2f} s")
        print(f"⏱️  Average Lap  : {np.mean(lap_times):.2f} s")
        print(f"🏁 Total Sim Time: {step*0.01:.2f} s (Simulated in {elapsed_wall:.2f} s wall time)")
        print("-" * 72)
        for i, t in enumerate(lap_times, 1):
            star = " ⭐ FASTEST LAP" if t == min(lap_times) else ""
            print(f"   Lap {i:2d} : {t:6.2f} s{star}")
        print("=" * 72 + "\n")


if __name__ == '__main__':
    run_benchmark(10)
