# Upstream Repositories & Patch Notes

This benchmark repository keeps lightweight scripts, configs, documentation, curated logs, and upstream diffs rather than duplicating full third-party codebases.

## Upstream Bases

| Project | Repository | Commit / Tag | Local Modifications |
|---|---|---|---|
| **LeRobot (Seeed fork)** | `https://github.com/Seeed-Projects/lerobot.git` | `d490e472a5d1a207cfe0255caaaf74b6d66e4656` (`lerobot 0.7.1`) | 7 files modified (`+227 / -36`), saved in `soarm-lerobot-modifications.patch`, plus custom recording script `scripts/soarm_manual_record.py` and config `configs/soarm/` |
| **Isaac-GR00T** | `https://github.com/NVIDIA/Isaac-GR00T.git` | `4af2b622892f7dcb5aae5a3fb70bcb02dc217b96` (`n1.5-release`) | Unmodified upstream (paired with custom client `scripts/gr00t_so101_client.py`) |

## What `soarm-lerobot-modifications.patch` Changes

1. `src/lerobot/robots/so_follower/config_so_follower.py` (+2) — SO-101 follower config extension (`hold_position_on_connect` / position-mode support).
2. `src/lerobot/robots/so_follower/so_follower.py` (+37/-...) — adds `_configure_position_mode()` and keeps safe position-hold behavior on connect/disconnect.
3. `src/lerobot/rollout/strategies/core.py` (+50/-...) — adds `_verify_soarm_return()` to verify SO-ARM reaches its captured initial arm (`<= 1°`) and gripper (`<= 2%`) positions during `return_to_initial_position()`.
4. `src/lerobot/scripts/lerobot_record.py` (+111/-...) — manual episode recording integration and keyboard control flow adjustments.
5. `src/lerobot/utils/keyboard_input.py` (+8/-...) — adds `suspend_as_escape` option to `TerminalKeyListener`.
6. `src/lerobot/utils/rerun_visualization.py` (+46/-...) — adds control-status panel / blueprint handling and `follow_latest` support for Rerun visualization.
7. `src/lerobot/utils/visualization_utils.py` (+9/-...) — threads new visualization parameters through `init_visualization()` / `log_visualization_data()`.

## How to Apply

```bash
git clone https://github.com/Seeed-Projects/lerobot.git soarm-lerobot
cd soarm-lerobot
git checkout d490e472a5d1a207cfe0255caaaf74b6d66e4656
git apply /path/to/so101-vla-benchmark/patches/soarm-lerobot-modifications.patch
cp /path/to/so101-vla-benchmark/scripts/soarm_manual_record.py src/lerobot/scripts/
mkdir -p examples/soarm
cp /path/to/so101-vla-benchmark/scripts/record_chapter12.sh examples/soarm/
cp /path/to/so101-vla-benchmark/configs/soarm/chapter12_manual.yaml examples/soarm/
```
