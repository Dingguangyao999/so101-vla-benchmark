# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LeRobot manual recording adapted for SO-ARM keyboard, Home, and disconnect controls."""

import logging
import sys
from contextlib import ExitStack, suppress
from math import isfinite
from queue import Empty, SimpleQueue
from threading import Event
from time import monotonic

from lerobot.datasets import LeRobotDataset
from lerobot.processor import RobotAction, RobotObservation
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.utils.keyboard_input import TerminalKeyListener

logger = logging.getLogger(__name__)

_GRIPPER = "gripper.pos"
_HOME_SPEED_DEG_S = 35.0
_HOME_GRIPPER_SPEED_PERCENT_S = 35.0
_HOME_ARM_MAX_LEAD_DEG = 5.0
_HOME_GRIPPER_MAX_LEAD = 5.0
_HOME_TOLERANCE_DEG = 1.0
_HOME_GRIPPER_TOLERANCE = 2.0
_HOME_SETTLE_S = 0.25
_HOME_MAX_SAMPLE_GAP_S = 0.15
_FOLLOW_TOLERANCE_DEG = 5.0
_FOLLOW_GRIPPER_TOLERANCE = 10.0
_HOME_TIMEOUT_S = 45.0
_HOME_STALL_S = 5.0
_JOINT_LABELS = {
    "shoulder_pan.pos": "底座旋转",
    "shoulder_lift.pos": "肩部升降",
    "elbow_flex.pos": "肘部弯曲",
    "wrist_flex.pos": "腕部弯曲",
    "wrist_roll.pos": "腕部旋转",
}
_KEYS = "H 设置 Home | B 回 Home | T 跟随 | C 开始 | S 保存并回 Home | A 放弃 | Esc/Ctrl+Z 保持 | Q 结束"
_VIEWER_KEYS = (
    "H Set Home · B Return · T Follow · C Record · S Save + Return · A Discard · Esc/Ctrl+Z Hold · Q Quit"
)


def _advance_home_target(
    previous: float, goal: float, actual: float, step: float, lead_limit: float
) -> float:
    # Accumulate the command across ticks so a step below servo deadband can still
    # move the joint. Bound the outstanding position error when the arm falls behind.
    target = previous + max(-step, min(step, goal - previous))
    return max(actual - lead_limit, min(actual + lead_limit, target))


def disconnect_follower(robot: SOFollower) -> None:
    """Release the motor bus even if one of the follower's cameras failed to open."""
    with ExitStack() as cleanup:
        for camera in robot.cameras.values():
            if camera.is_connected:
                cleanup.callback(camera.disconnect)
        if robot.bus.is_connected:
            cleanup.callback(robot.bus.disconnect, disable_torque=robot.config.disable_torque_on_disconnect)


class ManualSOArmRecording:
    """Keep keyboard requests, arm targets and dataset writes on one control loop."""

    def __init__(self, dataset: LeRobotDataset, action_keys: tuple[str, ...], episode_limit: int) -> None:
        """Use the connected SO-ARM's action keys and a per-session save limit."""
        self.dataset = dataset
        self.action_keys = action_keys
        self.arm_keys = tuple(key for key in action_keys if key != _GRIPPER)
        self.episode_limit = episode_limit
        self.keys: SimpleQueue[str] = SimpleQueue()
        self.hold_requested = Event()
        self.home: RobotAction | None = None
        self.hold: RobotAction | None = None
        self.home_command: RobotAction | None = None
        self.home_deadline: float | None = None
        self.waiting_home_sample = False
        self.home_key = "B"
        self.last_home_tick = 0.0
        self.home_gripper_started = False
        self.home_settled_since: float | None = None
        self.home_progress: tuple[bool, float, float] | None = None
        self.following = False
        self.recording = False
        self.saved = 0
        self.last_feedback = "Align the leader and press T."

    def start_keyboard(self) -> TerminalKeyListener:
        """Require a focused terminal for keys that can initiate movement."""
        if not sys.stdin.isatty() or sys.platform == "win32":
            raise RuntimeError("SO-ARM manual recording requires an interactive POSIX terminal.")

        def enqueue(key: str) -> None:
            key = key.lower()
            if key == "esc":
                self.hold_requested.set()
            elif key in {"h", "b", "t", "c", "s", "a", "q"}:
                self.keys.put(key)

        listener = TerminalKeyListener(enqueue, suspend_as_escape=True)
        listener.start()
        logger.info("请在此终端按键，无需回车。%s", _KEYS)
        logger.info("先对齐主臂和从臂，再按 T。本次录制上限：%s。", self.episode_limit or "不限")
        return listener

    def _report(self, key: str, message: str, status: str, *, warning: bool = False) -> None:
        self.last_feedback = f"[{key}] {status}"
        logger.log(logging.WARNING if warning else logging.INFO, "[%s] %s", key, message)

    def viewer_status(self) -> str:
        """Show controls and their outcome in the preview; never write them to an episode."""
        motion = (
            ("Returning Home: gripper" if self.home_gripper_started else "Returning Home: arm")
            if self.home_deadline is not None
            else "Following"
            if self.following
            else "Holding"
        )
        if self.recording:
            episode = "Recording"
        else:
            episode = "Awaiting save/discard" if self.dataset.has_pending_frames() else "Idle"
        return (
            f"**In the capture terminal:** {_VIEWER_KEYS}\n\n"
            f"**Arm:** {motion} · **Episode:** {episode} · **Home:** {'Set' if self.home else 'Not set'}\n\n"
            f"**Saved this run:** {self.saved} / {self.episode_limit or 'unlimited'} · "
            f"**Dataset total:** {self.dataset.num_episodes}\n\n"
            f"**Last action:** {self.last_feedback}"
        )

    def _pose(self, values: RobotAction | RobotObservation) -> RobotAction:
        pose = {key: float(values[key]) for key in self.action_keys}
        if not all(isfinite(value) for value in pose.values()):
            raise ValueError("SO-ARM reported a non-finite joint position.")
        return pose

    def _begin_home(self, pose: RobotAction, now: float, key: str) -> None:
        self.following = False
        self.hold = pose
        self.home_command = pose.copy()
        self.home_key = key
        self.last_home_tick = now
        self.home_deadline = now + _HOME_TIMEOUT_S
        self.home_gripper_started = False
        self.home_settled_since = None
        self.home_progress = None
        self._report(
            key,
            "开始回 Home，先回关节姿态，再恢复夹爪开度。按 Esc 可停止。",
            "Returning Home: arm first, then gripper. Esc stops.",
        )

    def _handle_key(self, key: str, pose: RobotAction, leader: RobotAction, now: float) -> bool:
        if key == "esc":
            self.hold = pose
            self.following = self.recording = False
            self.home_deadline = None
            self._report(
                "Esc",
                "已保持当前位置。若有未保存的回合，S 保存并回 Home，A 放弃。",
                "Holding. S saves and returns; A discards.",
            )
            return True

        active_episode = self.recording or self.dataset.has_pending_frames()
        if key == "q":
            if active_episode:
                self._report(
                    "Q",
                    "当前回合还未处理。请先按 S 保存并回 Home，或按 A 放弃。",
                    "S saves and returns; A discards.",
                    warning=True,
                )
                return True
            self._report("Q", "结束采集，正在关闭设备并写完数据集。", "Finishing capture.")
            return False

        if self.home_deadline is not None:
            self._report(
                key.upper(),
                "正在回 Home，等待到位或按 Esc 停止。",
                "Returning Home. Esc stops.",
                warning=True,
            )
            return True

        if key == "h" and not active_episode:
            self.home = pose
            self._report(
                "H", "已记录从臂关节位置和夹爪开度，作为本次采集的 Home。", "Arm and gripper Home set."
            )
        elif key == "b" and not active_episode:
            if self.home is None:
                self._report("B", "尚未设置 Home，请先按 H。", "Set Home with H first.", warning=True)
            else:
                self._begin_home(pose, now, "B")
        elif key in {"h", "b"}:
            self._report(
                key.upper(),
                "请先按 S 保存并回 Home，或按 A 放弃当前回合。",
                "S saves and returns; A discards.",
                warning=True,
            )
        elif key == "t" and not self.following:
            joint = max(self.arm_keys, key=lambda name: abs(float(leader[name]) - float(pose[name])))
            gap = abs(float(leader[joint]) - float(pose[joint]))
            grip_gap = abs(float(leader[_GRIPPER]) - float(pose[_GRIPPER]))
            if gap <= _FOLLOW_TOLERANCE_DEG and grip_gap <= _FOLLOW_GRIPPER_TOLERANCE:
                self.following = True
                self._report("T", "跟随已开启。设置 Home 后按 C 开始录制。", "Following enabled.")
            else:
                differences = []
                if gap > _FOLLOW_TOLERANCE_DEG:
                    differences.append(
                        f"{_JOINT_LABELS.get(joint, joint)}（{joint.removesuffix('.pos')}）差 {gap:.1f}°，"
                        f"主臂 {float(leader[joint]):.1f}°，从臂 {float(pose[joint]):.1f}°"
                        f"（需小于等于 {_FOLLOW_TOLERANCE_DEG:g}°）"
                    )
                if grip_gap > _FOLLOW_GRIPPER_TOLERANCE:
                    differences.append(
                        f"夹爪开度差 {grip_gap:.1f} 个百分点（需小于等于 {_FOLLOW_GRIPPER_TOLERANCE:g}）"
                    )
                joint_name = joint.removesuffix(".pos")
                self._report(
                    "T",
                    f"未开启跟随。请微调主臂：{'；'.join(differences)}。",
                    f"Align leader: {joint_name} gap {gap:.1f}°, gripper gap {grip_gap:.1f}%. See terminal.",
                    warning=True,
                )
        elif key == "t":
            self._report("T", "当前已经在跟随。", "Already following.")
        elif key == "c" and not active_episode:
            if self.episode_limit and self.saved >= self.episode_limit:
                self._report(
                    "C", "已达本次录制上限。可以按 B 回 Home，或按 Q 结束。", "Episode limit reached."
                )
            elif self.home is None or not self.following:
                self._report(
                    "C",
                    "开始录制前请按 H 设置 Home，并按 T 开启跟随。",
                    "Set Home and enable following.",
                    warning=True,
                )
            else:
                self.recording = True
                episode = self.dataset.num_episodes + 1
                self._report(
                    "C",
                    f"开始录制第 {episode} 条。S 保存并回 Home，A 放弃。",
                    f"Recording episode {episode}.",
                )
        elif key == "c":
            self._report(
                "C",
                "当前回合还未处理。S 保存并回 Home，A 放弃。",
                "An episode is already open.",
                warning=True,
            )
        elif key == "s" and active_episode:
            self.recording = False
            if not self.dataset.has_pending_frames():
                self._report("S", "本回合没有采到帧，未保存。", "No frames to save.", warning=True)
            else:
                self._report("S", "已停止录制，正在保存本回合。", "Saving episode.")
                self.dataset.save_episode()
                self.saved += 1
                self.waiting_home_sample = self.home is not None
                self._report(
                    "S",
                    f"保存完成。数据集共 {self.dataset.num_episodes} 条。即将自动回 Home。",
                    "Episode saved.",
                )
        elif key == "a" and active_episode:
            self.recording = False
            self.dataset.clear_episode_buffer()
            self._report("A", "已放弃当前未保存的回合。", "Unsaved episode discarded.")
        elif key in {"s", "a"}:
            self._report(
                key.upper(), "当前没有可处理的回合。请按 C 开始录制。", "No open episode.", warning=True
            )
        return True

    def _home_stalled(self, gripper: bool, error: float, now: float) -> bool:
        progress = self.home_progress
        min_change = 0.5 if gripper else 0.25
        if progress is None or progress[0] != gripper or progress[2] - error >= min_change:
            self.home_progress = (gripper, now, error)
            return False
        tolerance = _HOME_GRIPPER_TOLERANCE if gripper else _HOME_TOLERANCE_DEG
        return error > tolerance and now - progress[1] >= _HOME_STALL_S

    def _return_target(self, pose: RobotAction, now: float) -> RobotAction:
        assert self.home is not None and self.hold is not None
        assert self.home_deadline is not None and self.home_command is not None
        remaining = {key: float(self.home[key]) - float(pose[key]) for key in self.arm_keys}
        grip_remaining = float(self.home[_GRIPPER]) - float(pose[_GRIPPER])
        worst_joint, worst_error = max(remaining.items(), key=lambda item: abs(item[1]))
        arm_error, grip_error = abs(worst_error), abs(grip_remaining)
        arm_in_range = arm_error <= _HOME_TOLERANCE_DEG
        sample_gap = now - self.last_home_tick
        self.last_home_tick = now
        timed_out = now >= self.home_deadline
        if timed_out or self._home_stalled(arm_in_range, grip_error if arm_in_range else arm_error, now):
            self.home_deadline = None
            self.hold = pose
            reason = "超时" if timed_out else "连续 5 秒无进展"
            status_reason = "timed out" if timed_out else "stalled"
            joint_name = worst_joint.removesuffix(".pos")
            joint_label = _JOINT_LABELS.get(worst_joint, joint_name)
            self._report(
                self.home_key,
                f"回 Home {reason}，已保持实际位置。{joint_label}差 {arm_error:.1f}°，"
                f"夹爪开度差 {grip_error:.1f} 个百分点。",
                f"Home {status_reason}. {joint_name} gap {arm_error:.1f}°, gripper gap {grip_error:.1f}%.",
                warning=True,
            )
            return self.hold

        if arm_in_range and not self.home_gripper_started:
            self.home_gripper_started = True
            self._report(self.home_key, "关节已接近 Home，正在恢复夹爪开度。", "Restoring gripper opening.")
        if arm_in_range and grip_error <= _HOME_GRIPPER_TOLERANCE:
            if self.home_settled_since is None or sample_gap > _HOME_MAX_SAMPLE_GAP_S:
                self.home_settled_since = now
            elif now - self.home_settled_since >= _HOME_SETTLE_S:
                self.home_deadline = None
                self.hold = self.home.copy()
                self._report(
                    self.home_key,
                    "关节与夹爪均已稳定回到 Home。主从臂重新对齐后按 T 恢复跟随。",
                    "Arm and gripper Home reached. Align leader before T.",
                )
                return self.hold
        else:
            self.home_settled_since = None

        step_time = max(0.0, min(sample_gap, 0.05))
        step = _HOME_SPEED_DEG_S * step_time
        if arm_in_range:
            grip_step = _HOME_GRIPPER_SPEED_PERCENT_S * step_time
            gripper_target = _advance_home_target(
                float(self.home_command[_GRIPPER]),
                float(self.home[_GRIPPER]),
                float(pose[_GRIPPER]),
                grip_step,
                _HOME_GRIPPER_MAX_LEAD,
            )
        else:
            gripper_target = pose[_GRIPPER] if self.home_gripper_started else self.hold[_GRIPPER]
        self.home_command = {
            **{
                key: _advance_home_target(
                    float(self.home_command[key]),
                    float(self.home[key]),
                    float(pose[key]),
                    step,
                    _HOME_ARM_MAX_LEAD_DEG,
                )
                for key in self.arm_keys
            },
            _GRIPPER: gripper_target,
        }
        return self.home_command

    def action(self, observation: RobotObservation, leader_action: RobotAction) -> RobotAction | None:
        """Select one command from the measured pose and queued controls; None means quit."""
        pose = self._pose(observation)
        leader = self._pose(leader_action)
        now = monotonic()
        if self.hold is None:
            self.hold = pose
        key = ""
        if self.hold_requested.is_set():
            self.hold_requested.clear()
            # A queued return/follow request must not restart motion after Esc.
            with suppress(Empty):
                while True:
                    self.keys.get_nowait()
            key = "esc"
        else:
            with suppress(Empty):
                key = self.keys.get_nowait()
        if self.waiting_home_sample:
            self.waiting_home_sample = False
            if key not in {"esc", "q"}:
                # Saving can block for video encoding. Start from a new arm reading.
                self._begin_home(pose, now, "S")
        if key and not self._handle_key(key, pose, leader, now):
            return None
        if self.home_deadline is not None:
            return self._return_target(pose, now)
        return leader if self.following else self.hold
