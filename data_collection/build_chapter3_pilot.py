# -*- coding: utf-8 -*-
"""Pilot multimodal CARLA collector for Chapter 3."""
from __future__ import annotations

import argparse
import json
import math
import queue
import random
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import carla  # type: ignore
import gym  # type: ignore
import easycarla  # noqa: F401

CAMERA_NAMES = ("left_front", "front", "right_front")


def wrap_angle_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def local_xy(origin: carla.Transform, point: carla.Location) -> List[float]:
    dx = point.x - origin.location.x
    dy = point.y - origin.location.y
    yaw = math.radians(origin.rotation.yaw)
    # Dataset convention: x forward, y left in the current ego frame.
    return [float(math.cos(yaw) * dx + math.sin(yaw) * dy),
            float(-math.sin(yaw) * dx + math.cos(yaw) * dy)]


def speed_mps(vehicle: carla.Vehicle) -> float:
    v = vehicle.get_velocity()
    return float(math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z))


def accel_mps2(vehicle: carla.Vehicle) -> float:
    a = vehicle.get_acceleration()
    return float(math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z))


def yaw_rate(vehicle: carla.Vehicle) -> float:
    r = vehicle.get_angular_velocity()
    return float(math.radians(r.z))


def nearest_junction_distance(world_map: carla.Map, transform: carla.Transform,
                              look_ahead: float = 30.0,
                              look_back: float = 12.0) -> Tuple[bool, float]:
    wp = world_map.get_waypoint(transform.location, project_to_road=True,
                                lane_type=carla.LaneType.Driving)
    if wp is None:
        return False, float("inf")
    if wp.is_junction:
        return True, 0.0
    best = float("inf")
    cur, travelled = wp, 0.0
    while travelled < look_ahead:
        nxt = cur.next(2.0)
        if not nxt:
            break
        cur, travelled = nxt[0], travelled + 2.0
        if cur.is_junction:
            best = travelled
            break
    cur, travelled = wp, 0.0
    while travelled < look_back:
        prev = cur.previous(2.0)
        if not prev:
            break
        cur, travelled = prev[0], travelled + 2.0
        if cur.is_junction:
            best = min(best, travelled)
            break
    return best < float("inf"), float(best)


def route_command(world_map: carla.Map, vehicle: carla.Vehicle) -> str:
    """Topology cue for the existing Traffic Manager pilot.

    The current environment has no explicit destination route. This is a
    provisional cue derived from lane topology; it is retained in metadata and
    should later be replaced by a GlobalRoutePlanner RoadOption label.
    """
    tf = vehicle.get_transform()
    wp = world_map.get_waypoint(tf.location, project_to_road=True,
                                lane_type=carla.LaneType.Driving)
    if wp is None:
        return "UNKNOWN"
    candidates = wp.next(8.0)
    if not candidates:
        return "UNKNOWN"
    best = min(candidates, key=lambda w: abs(wrap_angle_deg(
        w.transform.rotation.yaw - tf.rotation.yaw)))
    delta = wrap_angle_deg(best.transform.rotation.yaw - wp.transform.rotation.yaw)
    if abs(delta) < 15:
        return "STRAIGHT"
    return "LEFT" if delta < 0 else "RIGHT"


def scene_level(world_map: carla.Map, vehicle: carla.Vehicle,
                hard_radius: float) -> Tuple[str, bool, float]:
    near, dist = nearest_junction_distance(world_map, vehicle.get_transform(),
                                           look_ahead=hard_radius)
    return ("hard" if near else "easy"), bool(near), float(dist if near else -1.0)


class TriView:
    def __init__(self, world: carla.World, ego: carla.Vehicle,
                 width: int, height: int, fov: float):
        self.queues: Dict[str, queue.Queue] = {
            name: queue.Queue(maxsize=4) for name in CAMERA_NAMES
        }
        self.actors: List[carla.Sensor] = []
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(width))
        bp.set_attribute("image_size_y", str(height))
        bp.set_attribute("fov", str(fov))
        transforms = {
            "left_front": carla.Transform(
                carla.Location(x=1.45, y=-0.75, z=1.55),
                carla.Rotation(pitch=-5.0, yaw=0.0)),
            "front": carla.Transform(
                carla.Location(x=1.55, y=0.0, z=1.55),
                carla.Rotation(pitch=-5.0, yaw=0.0)),
            "right_front": carla.Transform(
                carla.Location(x=1.45, y=0.75, z=1.55),
                carla.Rotation(pitch=-5.0, yaw=0.0)),
        }
        for name in CAMERA_NAMES:
            sensor = world.spawn_actor(bp, transforms[name], attach_to=ego)
            sensor.listen(self._callback(name))
            self.actors.append(sensor)

    def _callback(self, name: str):
        def callback(image):
            q = self.queues[name]
            while q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put((int(image.frame), int(image.width), int(image.height), bytes(image.raw_data)))
        return callback

    def get(self, timeout: float = 3.0) -> Dict[str, tuple]:
        return {name: self.queues[name].get(timeout=timeout)
                for name in CAMERA_NAMES}
    def destroy(self):
        for actor in self.actors:
            try:
                actor.stop()
            except Exception:
                pass
            try:
                actor.destroy()
            except Exception:
                pass
        self.actors.clear()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default=r"F:\carla_dataset_v1")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=20261206)
    p.add_argument("--vehicles", type=int, default=35)
    p.add_argument("--walkers", type=int, default=0)
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--hard-radius", type=float, default=30.0)
    p.add_argument("--easy-period", type=float, default=1.0)
    p.add_argument("--hard-period", type=float, default=0.5)
    p.add_argument("--min-distance", type=float, default=2.0)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--height", type=int, default=224)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    root = Path(args.output)
    image_root = root / "images"
    ann_root = root / "annotations"
    image_root.mkdir(parents=True, exist_ok=True)
    ann_root.mkdir(parents=True, exist_ok=True)
    manifest_path = ann_root / "samples.jsonl"
    summary_path = root / "collection_summary.json"

    params = {
        "number_of_vehicles": args.vehicles,
        "number_of_walkers": args.walkers,
        "dt": args.dt,
        "ego_vehicle_filter": "vehicle.tesla.model3",
        "surrounding_vehicle_spawned_randomly": True,
        "port": args.port,
        "client_timeout": 30.0,
        "town": "Town10HD_Opt",
        "use_current_world": True,
        "max_time_episode": args.max_steps,
        "max_waypoints": 12,
        "visualize_waypoints": False,
        "desired_speed": 8.0,
        "max_ego_spawn_times": 200,
        "view_mode": "top",
        "traffic": "on",
        "lidar_max_range": 50.0,
        "max_nearby_vehicles": 5,
    }

    env = None
    tri = None
    all_records = []
    counts = {"easy": 0, "hard": 0}
    try:
        print(f"[INFO] Connecting to CARLA localhost:{args.port}")
        env = gym.make("carla-v0", params=params)
        unwrapped = env.unwrapped
        world = unwrapped.world
        world_map = world.get_map()
        print(f"[INFO] World: {world_map.name}")

        with manifest_path.open("w", encoding="utf-8") as manifest:
            for episode in range(args.episodes):
                print(f"[INFO] Starting episode {episode + 1}/{args.episodes}")
                env.reset()
                ego = unwrapped.ego
                tri = TriView(world, ego, args.width, args.height, 90.0)
                for _ in range(3):
                    unwrapped._tick_world(wait_for_lidar=True)
                    tri.get(timeout=3.0)

                records: List[dict] = []
                history = deque(maxlen=3)
                pending: List[dict] = []
                last_saved_time = -1e9
                last_saved_loc = None
                sim_step = 0
                episode_dir = image_root / f"episode_{episode:03d}"
                episode_dir.mkdir(parents=True, exist_ok=True)

                while sim_step < args.max_steps:
                    try:
                        obs, reward, cost, done, info, action = unwrapped.step_autopilot()
                        images = tri.get(timeout=3.0)
                    except Exception as exc:
                        print(f"[WARN] episode {episode} step {sim_step}: {exc}")
                        break

                    tf = ego.get_transform()
                    now = sim_step * args.dt
                    spd, acc, yr = speed_mps(ego), accel_mps2(ego), yaw_rate(ego)
                    level, is_junction, dist_junction = scene_level(
                        world_map, ego, args.hard_radius)
                    cmd = route_command(world_map, ego)
                    state = {
                        "time": now,
                        "transform": tf,
                        "speed": spd,
                        "acceleration": acc,
                        "yaw_rate": yr,
                        "command": cmd,
                        "level": level,
                        "is_intersection": is_junction,
                        "distance_to_intersection": dist_junction,
                        "reward": float(reward),
                        "cost": float(cost),
                        "action": [float(x) for x in np.asarray(action).reshape(-1)[:3]],
                    }

                    # Resolve pending samples after the episode, when the full state history is available.
                    records.append(state)
                    history.append({"time": now, "location": tf.location})
                    period = args.hard_period if level == "hard" else args.easy_period
                    moved = (last_saved_loc is None or
                             tf.location.distance(last_saved_loc) >= args.min_distance)
                    if now - last_saved_time >= period and moved:
                        sample_id = f"ep{episode:03d}_step{sim_step:05d}"
                        image_paths = {}
                        for name, image in images.items():
                            pth = episode_dir / f"{sample_id}_{name}.png"
                            frame_id, width, height, raw = image
                            rgba = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 4))
                            Image.fromarray(rgba[:, :, :3][:, :, ::-1]).save(str(pth), format="PNG")
                            image_paths[name] = str(pth)
                        hist_points = [local_xy(tf, h["location"]) for h in list(history)]
                        item = {
                            "sample_id": sample_id,
                            "episode": episode,
                            "step": sim_step,
                            "time": now,
                            "images": image_paths,
                            "route_command": cmd,
                            "scene_level": level,
                            "is_intersection": bool(is_junction),
                            "distance_to_intersection": float(dist_junction),
                            "ego_state": {"speed": spd, "acceleration": acc, "yaw_rate": yr},
                            "history_trajectory": hist_points,
                            "action": state["action"],
                            "reward": float(reward),
                            "cost": float(cost),
                            "metadata": {"town": world_map.name, "dt": args.dt,
                                         "hard_radius": args.hard_radius},
                            "transform": {"x": tf.location.x, "y": tf.location.y,
                                          "z": tf.location.z, "yaw": tf.rotation.yaw},
                            "origin_transform": tf,
                        }
                        pending.append(item)
                        last_saved_time, last_saved_loc = now, tf.location
                    sim_step += 1
                    if done:
                        break

                for item in list(pending):
                    origin = item["origin_transform"]
                    points = []
                    for target in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
                        r = min(records, key=lambda x: abs((x["time"] - item["time"]) - target), default=None)
                        if r is None or abs((r["time"] - item["time"]) - target) > args.dt * 0.65:
                            points = []
                            break
                        points.append(local_xy(origin, r["transform"].location))
                    if len(points) == 6:
                        item["future_trajectory"] = points
                        serializable = dict(item)
                        serializable.pop("origin_transform", None)
                        manifest.write(json.dumps(serializable, ensure_ascii=False) + "\n")
                        manifest.flush()
                        all_records.append(serializable)
                        counts[item["scene_level"]] += 1
                    else:
                        for pth in item.get("images", {}).values():
                            Path(pth).unlink(missing_ok=True)
                    pending.remove(item)
                for item in pending:
                    for pth in item.get("images", {}).values():
                        Path(pth).unlink(missing_ok=True)
                tri.destroy()
                tri = None
                print(f"[INFO] episode {episode} finished; valid samples so far: {len(all_records)}")

        summary = {"num_samples": len(all_records), "easy": counts["easy"],
                   "hard": counts["hard"], "episodes": args.episodes,
                   "dt": args.dt, "easy_period": args.easy_period,
                   "hard_period": args.hard_period, "hard_radius": args.hard_radius,
                   "output": str(root)}
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if tri is not None:
            tri.destroy()
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
