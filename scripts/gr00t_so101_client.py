#!/usr/bin/env python3
"""Run the GR00T N1.5 SO-101 client in the patched soarm-lerobot environment.

Apply patches/soarm-lerobot-modifications.patch to LeRobot and install pyzmq
and msgpack in that environment before running this script.

Safety note: place the arm in a physically supported safe pose before connecting,
because motor mode configuration briefly cycles torque during connect().
"""

import argparse
from contextlib import ExitStack
from io import BytesIO
import json
import logging
from math import ceil
import os
from pathlib import Path
from socket import create_connection
import subprocess
import time

import msgpack
import numpy as np
import zmq
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.utils.rerun_visualization import init_rerun, shutdown_rerun


JOINTS = tuple(
    f"{name}.pos"
    for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
)
CAMERAS = ("front", "wrist")
CHUNK_LENGTH = 16
PREVIEW_INTERVAL = 0.1


def pack_array(value):
    if not isinstance(value, np.ndarray):
        raise TypeError(f"Cannot serialize {type(value).__name__}")
    with BytesIO() as stream:
        np.save(stream, value, allow_pickle=False)
        return {"__ndarray_class__": True, "as_npy": stream.getvalue()}


def unpack_value(value):
    if "__ndarray_class__" in value:
        return np.load(BytesIO(value["as_npy"]), allow_pickle=False)
    if "__ModalityConfig_class__" in value:
        return json.loads(value["as_json"])
    return value


def request(socket, endpoint, data=None):
    message = {"endpoint": endpoint}
    if data is not None:
        message["data"] = data
    try:
        socket.send(msgpack.packb(message, default=pack_array, use_bin_type=True))
        result = msgpack.unpackb(socket.recv(), raw=False, object_hook=unpack_value)
    except zmq.Again as error:
        raise RuntimeError(f"GR00T service timed out during {endpoint}.") from error
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def get_actions(socket, observation, instruction):
    state = np.array([[observation[joint] for joint in JOINTS]], dtype=np.float32)
    inputs = {
        "state.single_arm": state[:, :5],
        "state.gripper": state[:, 5:],
        "annotation.human.task_description": [instruction],
    }
    for camera in CAMERAS:
        inputs[f"video.{camera}"] = observation[camera][None]
    response = request(socket, "get_action", inputs)
    arm = response["action.single_arm"]
    gripper = response["action.gripper"]
    if arm.shape != (CHUNK_LENGTH, 5) or gripper.shape != (CHUNK_LENGTH, 1):
        raise ValueError(f"Unexpected GR00T action shapes: {arm.shape}, {gripper.shape}")
    actions = np.concatenate((arm, gripper), axis=1)
    if not np.isfinite(actions).all():
        raise ValueError("GR00T returned non-finite actions.")
    return actions


def _is_real_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def validate_calibration(robot) -> None:
    if not isinstance(robot.calibration, dict) or not robot.calibration:
        raise RuntimeError("No local SO-101 calibration found. Calibrate the arm with this --robot-id first.")
    all_joints = [key.removesuffix(".pos") for key in JOINTS]
    missing = [name for name in all_joints if name not in robot.calibration]
    if missing:
        raise RuntimeError(f"SO-101 calibration is missing joints: {', '.join(missing)}.")
    for name in all_joints:
        if name not in robot.bus.motors:
            raise RuntimeError(f"SO-101 bus configuration is missing motor: {name}.")
        calibration = robot.calibration[name]
        ticks = robot.bus.resolution(robot.bus.motors[name].model) - 1
        rmin = getattr(calibration, "range_min", None)
        rmax = getattr(calibration, "range_max", None)
        if not (_is_real_number(rmin) and _is_real_number(rmax) and 0 <= rmin < rmax <= ticks):
            raise RuntimeError(
                f"Invalid calibration range for {name}: range_min={rmin!r}, range_max={rmax!r}, ticks={ticks}."
            )


def joint_limits(robot):
    # The arm driver represents five joints in degrees about the calibrated midpoint
    # and the gripper as a percentage of its calibrated range.
    validate_calibration(robot)
    arm_joints = [key.removesuffix(".pos") for key in JOINTS[:-1]]
    ranges = []
    for name in arm_joints:
        calibration = robot.calibration[name]
        ticks = robot.bus.resolution(robot.bus.motors[name].model) - 1
        ranges.append((calibration.range_max - calibration.range_min) * 180.0 / ticks)
    limits = np.asarray(ranges)
    return np.append(-limits, 0.0), np.append(limits, 100.0)


def smooth_arm_target(target, previous, previous_change, weight, step_limit, acceleration_limit):
    change = weight * (target[:5] - previous)
    if acceleration_limit is not None:
        change = np.clip(change, previous_change - acceleration_limit, previous_change + acceleration_limit)
    if step_limit is not None:
        change = np.clip(change, -step_limit, step_limit)
    return np.r_[previous + change, target[5]]


def non_empty_str(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("Value must be a non-empty string.")
    return stripped


def parse_camera_source(value: str) -> int | str:
    stripped = value.strip()
    if not stripped:
        raise argparse.ArgumentTypeError("Camera source must be a non-empty device index or path.")
    if stripped.isdigit():
        return int(stripped)
    return str(Path(stripped))


def camera_configs(args):
    return {
        role: OpenCVCameraConfig(
            index_or_path=path, width=args.width, height=args.height, fps=args.fps, fourcc=args.fourcc
        )
        for role, path in zip(CAMERAS, (args.front_camera, args.wrist_camera), strict=True)
    }


def rerun_port_open(host, port):
    try:
        with create_connection((host, port), timeout=0.2):
            return True
    except OSError:
        return False


def start_rerun(args):
    import rerun as rr
    import rerun.blueprint as rrb
    import rerun_cli

    host = args.rerun_ip or "127.0.0.1"
    port = args.rerun_port
    session = "gr00t_camera_preview" if args.preview_only else "gr00t_so101_live"
    views = [rrb.Spatial2DView(origin=f"observation.{name}", name=name) for name in CAMERAS]
    if not args.preview_only:
        views.extend(
            rrb.TimeSeriesView(name=label, contents=[f"{label}.{key}" for key in JOINTS])
            for label in ("observation", "action")
        )
    layout = rrb.Grid(*views)
    if not args.preview_only:
        layout = rrb.Vertical(
            rrb.TextDocumentView(origin="control_status", name="Control status"),
            layout,
            row_shares=[1, 6],
        )
    blueprint = rrb.Blueprint(layout, rrb.TimePanel(timeline="log_time", play_state="following"))
    if host in {"127.0.0.1", "localhost"}:
        for key in ("NO_PROXY", "no_proxy"):
            os.environ[key] = ",".join(filter(None, (os.environ.get(key), "127.0.0.1", "localhost")))
        if rerun_port_open(host, port):
            raise RuntimeError(f"Rerun stream port {port} is in use. Specify a free --rerun-port.")
        rr.init(session, default_blueprint=blueprint)
        uri = rr.serve_grpc(grpc_port=port, default_blueprint=blueprint, server_memory_limit="128MiB")
        viewer = Path(rerun_cli.__file__).with_name("rerun")
        process = subprocess.Popen(
            [str(viewer), "--new", "--follow", uri],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            status = process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            pass
        else:
            raise RuntimeError(f"Rerun viewer exited during startup (status {status}).")
    else:
        if not rerun_port_open(host, port):
            raise RuntimeError(f"Rerun viewer is not listening at {host}:{port}.")
        init_rerun(session_name=session, ip=host, port=port, follow_latest=True)
    rr.send_blueprint(blueprint, make_active=True)
    logging.info("Rerun source: %s.", session)


def log_rerun_data(observation=None, action=None):
    import rerun as rr

    if observation is not None:
        for name in CAMERAS:
            rr.log(f"observation.{name}", rr.Image(observation[name]).compress())
        for key in JOINTS:
            if key in observation:
                rr.log(f"observation.{key}", rr.Scalars(float(observation[key])))
    if action is not None:
        for key in JOINTS:
            rr.log(f"action.{key}", rr.Scalars(float(action[key])))


def log_control_status(message):
    import rerun as rr

    rr.log("control_status", rr.TextDocument(message), static=True)


def run_preview(args):
    cameras = make_cameras_from_configs(camera_configs(args))
    with ExitStack() as cleanup:
        for camera in cameras.values():
            camera.connect()
            cleanup.callback(camera.disconnect)
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            images = {name: camera.read_latest() for name, camera in cameras.items()}
            log_rerun_data(observation=images)
            time.sleep(PREVIEW_INTERVAL)


def read_joint_positions(robot):
    values = robot.bus.sync_read("Present_Position", num_retry=robot.config.num_read_retries)
    pose = {f"{name}.pos": float(value) for name, value in values.items()}
    if not all(np.isfinite(pose[key]) for key in JOINTS):
        raise ValueError("Non-finite robot joint position.")
    return pose


def hold_current_position(robot, fps, *, wait_for_stability):
    target = read_joint_positions(robot)
    if robot.is_connected:
        sent = robot.send_action(target)
    elif robot.bus.is_connected:
        # Bus-only emergency hold when a camera dropped mid-run (robot.is_connected is False).
        goal_pos = {key.removesuffix(".pos"): value for key, value in target.items()}
        robot.bus.sync_write("Goal_Position", goal_pos)
        sent = dict(target)
    else:
        raise RuntimeError("Cannot hold position: motor bus is not connected.")
    if not wait_for_stability:
        return sent
    started = time.monotonic()
    stable_since = started
    anchor = target
    while True:
        now = time.monotonic()
        measured = read_joint_positions(robot)
        if any(abs(measured[key] - anchor[key]) > (1.0 if key == "gripper.pos" else 0.5) for key in JOINTS):
            anchor = measured
            stable_since = now
        if now - stable_since >= 0.5:
            return measured
        if now - started >= 3.0:
            raise RuntimeError("The arm did not stabilize after stopping. Holding position.")
        time.sleep(max(0.0, now + 1.0 / fps - time.monotonic()))


def disconnect_robot_safely(robot, *, had_primary_error: bool) -> None:
    """Disconnect motor bus (keeping torque enabled) and every connected camera independently."""
    errors = []
    if robot.bus.is_connected:
        try:
            robot.bus.disconnect(disable_torque=False)
        except Exception as exc:
            errors.append(f"bus disconnect failed: {exc}")
            logging.error("Failed to disconnect motor bus cleanly: %s", exc)
    for name, camera in robot.cameras.items():
        if camera.is_connected:
            try:
                camera.disconnect()
            except Exception as exc:
                errors.append(f"camera '{name}' disconnect failed: {exc}")
                logging.error("Failed to disconnect camera '%s': %s", name, exc)
    if errors and not had_primary_error:
        raise RuntimeError("Cleanup errors while disconnecting hardware: " + "; ".join(errors))


def run_trial(socket, robot, args, low, high, horizon, trial, trace):
    started = time.monotonic()
    deadline = started + args.timeout
    previous_arm = None
    previous_change = np.zeros(5)
    chunk = 0
    next_preview = 0.0
    return_path = []
    while time.monotonic() < deadline:
        observation = robot.get_observation()
        if args.trial_horizons:
            return_path.append({key: float(observation[key]) for key in JOINTS})
        if previous_arm is None:
            previous_arm = np.array([observation[key] for key in JOINTS[:5]])
        if args.display_rerun and time.monotonic() >= next_preview:
            log_rerun_data(observation=observation)
            next_preview = time.monotonic() + PREVIEW_INTERVAL
        requested_at = time.monotonic()
        actions = get_actions(socket, observation, args.lang_instruction)
        inference_ms = (time.monotonic() - requested_at) * 1000
        for step, target in enumerate(actions[:horizon]):
            start = time.monotonic()
            if start >= deadline:
                return return_path
            values = smooth_arm_target(
                np.clip(target, low, high),
                previous_arm,
                previous_change,
                args.arm_smoothing,
                args.arm_step_limit,
                args.arm_acceleration_limit,
            )
            sent = robot.send_action(dict(zip(JOINTS, map(float, np.clip(values, low, high)), strict=True)))
            sent_arm = np.array([sent[key] for key in JOINTS[:5]])
            previous_change = sent_arm - previous_arm
            previous_arm = sent_arm
            if trace is not None:
                row = {
                    "trial": trial,
                    "horizon": horizon,
                    "time_s": time.monotonic() - started,
                    "chunk": chunk,
                    "step": step,
                    "inference_ms": inference_ms,
                    "predicted": dict(zip(JOINTS, target.tolist(), strict=True)),
                    "sent": sent,
                    "measured": read_joint_positions(robot),
                }
                print(json.dumps(row), file=trace, flush=True)
            if args.display_rerun:
                preview = None
                if time.monotonic() >= next_preview:
                    preview = robot.get_observation()
                    next_preview = time.monotonic() + PREVIEW_INTERVAL
                log_rerun_data(observation=preview, action=sent)
            time.sleep(max(0.0, min(start + 1.0 / args.fps, deadline) - time.monotonic()))
        chunk += 1
    return return_path


def return_home(robot, home, route, fps, start):
    from lerobot.rollout.context import HardwareContext
    from lerobot.rollout.robot_wrapper import ThreadSafeRobot
    from lerobot.rollout.strategies.core import RolloutStrategy

    gripper = start["gripper.pos"]
    # Decimate the reversed path so waypoints are spaced >= 15° apart, keeping return smooth.
    waypoints = []
    last_kept = start
    for pose in reversed(route):
        if max(abs(pose[key] - last_kept[key]) for key in JOINTS[:5]) >= 15.0:
            waypoints.append(pose)
            last_kept = pose

    # Temporarily raise max_relative_target during return_home so gravity droop on shoulder_lift
    # does not starve lifting torque or clip RolloutStrategy's ±5° verification commands.
    previous_limit = robot.config.max_relative_target
    robot.config.max_relative_target = max(previous_limit, 8.0) if previous_limit is not None else None
    try:
        # Go back through observed poses before restoring the saved gripper position.
        # This lets the arm retrace its path around the table and box.
        for waypoint in waypoints:
            goal = {key: waypoint[key] for key in JOINTS[:5]} | {"gripper.pos": gripper}
            distance = max(abs(goal[key] - start[key]) for key in JOINTS[:5])
            count = max(1, ceil(distance * fps / 25.0))
            for step in range(1, count + 1):
                tick = time.monotonic()
                target = {key: start[key] + (goal[key] - start[key]) * step / count for key in JOINTS}
                robot.send_action(target)
                time.sleep(max(0.0, tick + 1.0 / fps - time.monotonic()))
            settle_deadline = time.monotonic() + 3.0
            while True:
                tick = time.monotonic()
                start = read_joint_positions(robot)
                joint = max(JOINTS[:5], key=lambda key: abs(goal[key] - start[key]))
                gap = abs(goal[joint] - start[joint])
                if gap <= 5.0:
                    break
                if tick >= settle_deadline:
                    if gap > 8.0:
                        raise RuntimeError(f"Home stopped at {joint}; measured position lagged by {gap:.1f}°.")
                    logging.warning("Waypoint %s lagged by %.1f° (<=8.0°); continuing toward Home.", joint, gap)
                    break
                bounded = {
                    key: start[key] + max(-6.0, min(6.0, goal[key] - start[key])) for key in JOINTS[:5]
                } | {"gripper.pos": gripper}
                robot.send_action(bounded)
                time.sleep(max(0.0, tick + 1.0 / fps - time.monotonic()))
        context = HardwareContext(ThreadSafeRobot(robot), teleop=None, initial_position=home)
        if not RolloutStrategy.return_to_initial_position(context, duration_s=2.0, fps=fps):
            raise RuntimeError("Home could not be verified. The trial series stopped.")
        return read_joint_positions(robot)
    finally:
        robot.config.max_relative_target = previous_limit


def run_robot(socket, args, trace=None):
    robot = SO101Follower(
        SO101FollowerConfig(
            id=args.robot_id,
            port=args.robot_port,
            cameras=camera_configs(args),
            use_degrees=True,
            hold_position_on_connect=True,
            disable_torque_on_disconnect=False,
            max_relative_target=args.max_relative_target,
        )
    )
    # Validate local calibration before touching motors or cameras.
    validate_calibration(robot)
    if not args.no_prompt:
        if args.display_rerun:
            log_control_status("Waiting. Place the arm in a supported safe pose, clear the workspace, then press Enter.")
        input(
            "将机械臂放在有支撑的安全采集起点附近（连接初始化期间会短暂切换舵机配置），清空工作区并移开双手。"
            "回到这个终端按 Enter 开始，Ctrl+C 停止。\n"
        )
    connect_attempted = False
    ready = False
    had_primary_error = False
    try:
        connect_attempted = True
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("Motor calibration does not match the saved SO-101 calibration.")
        low, high = joint_limits(robot)
        ready = True
        horizons = args.trial_horizons or [args.action_horizon]
        home = read_joint_positions(robot) if args.trial_horizons else None
        if home is not None:
            logging.info("Captured Home: %s", home)
            if trace is not None:
                print(json.dumps({"event": "home_captured", "target": home}), file=trace, flush=True)
        for trial, horizon in enumerate(horizons, 1):
            if trial > 1 and not args.no_prompt:
                input("已回 Home。确认桌面摆放后，按 Enter 开始下一组，Ctrl+C 停止。\n")
            logging.info(
                "Trial %d/%d for %.1f s. Chunk: %d/%d, target weight %.2f, step limit %s°, "
                "step change limit %s°.",
                trial, len(horizons), args.timeout, horizon, CHUNK_LENGTH, args.arm_smoothing,
                args.arm_step_limit, args.arm_acceleration_limit,
            )
            if args.display_rerun:
                log_control_status(f"Trial {trial}/{len(horizons)}: {horizon} actions per chunk. Ctrl+C stops.")
            route = run_trial(socket, robot, args, low, high, horizon, trial, trace)
            logging.info("Trial %d complete. Holding the measured pose until stable.", trial)
            if args.display_rerun:
                log_control_status(f"Trial {trial} complete. Holding position until stable.")
            stopped = hold_current_position(robot, args.fps, wait_for_stability=True)
            if trace is not None and home is not None:
                print(json.dumps({"event": "hold_verified", "trial": trial, "measured": stopped}), file=trace, flush=True)
            if home is not None:
                logging.info("Trial %d stabilized. Returning to the captured Home.", trial)
                if args.display_rerun:
                    log_rerun_data(observation=robot.get_observation())
                    log_control_status(f"Trial {trial} complete. Returning to Home.")
                measured = return_home(robot, home, route, args.fps, start=stopped)
                logging.info("Home verified after trial %d: %s", trial, measured)
                if trace is not None:
                    print(json.dumps({"event": "home_verified", "trial": trial, "measured": measured}),
                          file=trace, flush=True)
                if args.display_rerun:
                    log_rerun_data(observation=robot.get_observation())
                    log_control_status(f"Home verified after trial {trial}. Check the table before entering the next trial.")
    except (Exception, KeyboardInterrupt):
        had_primary_error = True
        if ready and robot.bus.is_connected:
            try:
                held = hold_current_position(robot, args.fps, wait_for_stability=False)
                if trace is not None:
                    print(json.dumps({"event": "stopped_in_hold", "sent": held}), file=trace, flush=True)
                logging.info("Trial stopped. Holding the current position with torque enabled.")
                if args.display_rerun:
                    log_control_status("Stopped. The arm is holding position with torque enabled.")
            except Exception as exc:
                logging.error("Could not update the hold target: %s. The client did not disable torque.", exc)
        elif connect_attempted and not ready:
            logging.warning(
                "Stopped during connection/calibration before ready. Motor configuration briefly disables "
                "torque during connect(); physically support the arm and verify torque state before releasing it."
            )
        raise
    finally:
        disconnect_robot_safely(robot, had_primary_error=had_primary_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=5555)
    parser.add_argument("--robot-port", type=non_empty_str)
    parser.add_argument("--robot-id", type=non_empty_str)
    parser.add_argument("--front-camera", type=parse_camera_source)
    parser.add_argument("--wrist-camera", type=parse_camera_source)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--lang-instruction", default="Pick up the object and place it at the target")
    parser.add_argument("--action-horizon", type=int, default=8, metavar="1..16")
    parser.add_argument(
        "--trial-horizons", type=int, nargs="+", metavar="1..16",
        help="Run these horizons in order and automatically return to the captured Home after each.",
    )
    parser.add_argument("--max-relative-target", type=float, default=3.0)
    parser.add_argument(
        "--arm-smoothing", type=float, default=1.0, help="Weight of each new arm target, 0 < weight <= 1."
    )
    parser.add_argument(
        "--arm-step-limit", type=float, help="Maximum change to the arm target in one control step, in degrees."
    )
    parser.add_argument(
        "--arm-acceleration-limit", type=float, help="Maximum change of the per-step arm displacement in degrees."
    )
    parser.add_argument(
        "--display-rerun", action="store_true", help="Show both cameras, observations and sent actions in Rerun."
    )
    parser.add_argument("--rerun-ip", help="Remote viewer address. Omit to open a local viewer on this desktop.")
    parser.add_argument("--rerun-port", type=int, default=9880)
    parser.add_argument("--trace-path", type=Path, help="Write new JSONL diagnostics during a live motion trial.")
    parser.add_argument("--timeout", type=float, default=20.0, help="Maximum motion time in seconds.")
    parser.add_argument(
        "--no-prompt", action="store_true", help="Start immediately without waiting for Enter confirmation."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Check the server without opening hardware.")
    modes.add_argument("--preview-only", action="store_true", help="Show both cameras without opening the arm.")
    args = parser.parse_args()
    cameras_provided = args.front_camera is not None and args.wrist_camera is not None
    if args.preview_only and not cameras_provided:
        parser.error("Camera preview requires --front-camera and --wrist-camera.")
    if not (args.check_only or args.preview_only) and not (args.robot_port and args.robot_id and cameras_provided):
        parser.error("Live use requires --robot-port, --robot-id, --front-camera and --wrist-camera.")
    if any(not 1 <= x <= CHUNK_LENGTH for x in (args.trial_horizons or [args.action_horizon])):
        parser.error("Action horizons must be between 1 and 16.")
    if min(args.fps, args.width, args.height) <= 0 or any(
        not np.isfinite(x) or x <= 0 for x in (args.timeout, args.max_relative_target)
    ):
        parser.error("Image dimensions, fps, timeout and max-relative-target must be positive.")
    if not 0 < args.arm_smoothing <= 1:
        parser.error("--arm-smoothing must be greater than 0 and at most 1.")
    for value, flag in (
        (args.arm_step_limit, "--arm-step-limit"),
        (args.arm_acceleration_limit, "--arm-acceleration-limit"),
    ):
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f"{flag} must be positive.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", force=True)
    try:
        with ExitStack() as cleanup:
            if args.preview_only or (args.display_rerun and not args.check_only):
                start_rerun(args)
                cleanup.callback(shutdown_rerun)
            if args.preview_only:
                run_preview(args)
                return
            context = cleanup.enter_context(zmq.Context())
            socket = cleanup.enter_context(context.socket(zmq.REQ))
            socket.linger = 0
            socket.sndtimeo = socket.rcvtimeo = 5000
            socket.connect(f"tcp://{args.policy_host}:{args.policy_port}")
            request(socket, "ping")
            modalities = request(socket, "get_modality_config")
            if modalities["video"]["modality_keys"] != ["video.front", "video.wrist"]:
                raise ValueError("The running service is not using the SO-ARM dual-camera configuration.")
            if modalities["action"]["delta_indices"] != list(range(CHUNK_LENGTH)):
                raise ValueError("The running service does not have the expected 16-step action chunk.")
            logging.info("GR00T server ready at %s:%d (front + wrist).", args.policy_host, args.policy_port)
            if not args.check_only:
                trace = None
                if args.trace_path is not None:
                    trace = cleanup.enter_context(args.trace_path.open("x", encoding="utf-8"))
                    logging.info("Motion diagnostics: %s", args.trace_path)
                run_robot(socket, args, trace=trace)
                if args.display_rerun:
                    log_control_status("Trial ended. The arm is holding position with torque enabled.")
                logging.info("Trial ended.")
    except KeyboardInterrupt:
        logging.info("Stopped.")
    except (EOFError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Client stopped: {error}\n")


if __name__ == "__main__":
    main()
