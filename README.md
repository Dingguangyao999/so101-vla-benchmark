# SO-101 VLA Pick-and-Place Benchmark (`ACT` / `GR00T N1.5` / `π0.5` / `Diffusion Policy`)

SO-101 双摄桌面抓放任务上对 **ACT**、**GR00T N1.5**、**π0.5（初版 v1 & 治本优化版 Opt-v2）** 与 **Diffusion Policy** 的完整训练配置、真机参数扫描、同台对照实测与部署指南。

![SO-101 桌面抓放示教俯视示意（ep0 / ep1 首帧）](assets/dataset_setup_ep0_ep1.jpg)

> 本次实验的 50 条示教数据（`825 MB`）和模型权重（约 `67 GB`）尚无公开下载链接。复现需要先采集自己的双摄示教数据，再训练所需模型。

---

## 1. 实验环境与数据集

- **机械臂**：SO-101 Follower（5 自由度 + 夹爪，Feetech 串口总线，标定 ID 示例 `so101_follower`）
- **双路相机**：`external`（桌面俯视）+ `wrist`（腕部近景），均为 `640×480 @ 30 FPS (MJPG)`
- **算力**：单卡 NVIDIA RTX 4090 D（`49,140 MiB` VRAM）
- **任务指令**：`Pick up the object and place it at the target`（将左侧竖立海绵抓起放入右侧纸盒）
- **示教数据**：50 条回合、`33,947` 帧、`30 FPS`（LeRobot v3.0；GR00T N1.5 使用对应 v2.1 转换副本）
  - 全部 50 条首帧海绵中心分布（`640×480`）：`X` 中位数 `204.6`（`p10=160.6, p90=288.7`），`Y` 中位数 `163.2`（`p10=127.9, p90=190.1`）
  - 示教单步最大 `|action - state| ≤ 5.20°`

---

## 2. 五版本模型实测总对比

| 模型版本 | 训练配置与收敛 | 最优真机推理参数 | 速度 / 精度 / 显存 | 真机效果与状态 |
|---|---|---|---|---|
| **ACT**<br>（`chunk_size=100`） | `100k` 步 | `--inference.type=sync`<br>`--policy.n_action_steps=60`（关闭时序集成）<br>`--robot.max_relative_target=5` | 离线 `5.60 ms`；真机 `29.80 Hz`、`0/1042` 超预算、单帧工作均值 `4.7 ms`、显存 `~2.98 GiB` | **唯一已在真机完成抓放入盒**（历史测试约第 `18s` 入盒）；同台对比优于 `temporal_ensemble_coeff=0.01`（工作均值翻倍至 `10.6 ms`） |
| **GR00T N1.5**<br>（`chunk=16`） | `10k` 步（`33m 37s`）、均值 Loss `0.0610` | **服务端** `--denoising-steps 4`<br>**客户端** `--trial-horizons 16 --max-relative-target 6`<br>`--arm-smoothing 0.30 --arm-step-limit 0.90 --arm-acceleration-limit 0.25 --timeout 50` | 推理中位 `50.5–50.9 ms`；实测单步变化 `P95=0.62°–0.88°`、滞后 `1.50°–2.46°`、GPU 总占 `~7.62 GiB` | 完整走出「张爪（`40.7%–50.1%`）→ 合爪 → 移至盒上方 → 松爪」节拍，5/5 次长行程自动回位通过；近期碰推海绵未入盒 |
| **π0.5 初版（v1）**<br>（`chunk_size=50`） | `5k` 步、`bs=4`（仅 `0.59` epoch）、全参 `4.14B`、`1h 45m 52s`、末 10 均 Loss `0.0116` | `--inference.type=rtc --inference.rtc.mode=guided`<br>`execution_horizon=10`、`queue_threshold=25`、`max_guidance_weight=10.0`、`EXP`<br>`num_inference_steps=5`、`interpolation_multiplier=2`、`max_relative_target=6` | 离线 6 帧（`d=5`）：`90.6 ms`、手臂 MAE `2.568°` / 夹爪 `0.958%`；真机 `29.94/59.88 Hz`、`0` 超预算、`starved 0`、往返 `136–153 ms`、显存 `~12.8 GiB` | `RTC guided` 流畅度完胜 `sync n=45`（掉频至 `27.38 Hz`、`172` 次限幅）；因训练不足未入盒 |
| **π0.5 优化版（Opt-v2）**<br>（`chunk_size=50`） | `10k` 步、`bs=8`（**`2.36` epochs**）、**冻结视觉塔**（`3.73B/4.14B`）、**纯光度增强**、`rtc_training_max_delay=10`、`5h 49m 42s`、末 10 均 Loss **`0.0080`** | `--inference.type=rtc --inference.rtc.mode=trained`（极速）或 `guided`（最平顺接缝）<br>`execution_horizon=10`、`queue_threshold=25`、`num_inference_steps=5`、`interpolation_multiplier=2`、`max_relative_target=6` | 离线 6 帧（`d=5`）：**手臂 MAE `1.918°`（-25.3%）、夹爪 `0.689%`（-28.1%）**；3 中间帧 **手臂 `1.297°`（-30.6%）、夹爪 `0.728%`（-20.9%）**；`trained` RTC **`87.8–89.4 ms`** / `guided` `101.3 ms` | 已完成离线 A/B 验收与全链路真机启动校验（加载 `8.8G` 权重固定需约 `60s`），待接回硬件开展抓放实测 |
| **Diffusion Policy**<br>（`horizon=64, n_act=32`） | `35k` 步、`bs=32`（**`32.99` epochs**）、双摄独立 `ResNet18`（`277.8M`）、`resize=[240,320]`、**纯光度增强**、`do_mask_loss_for_padding=true`、`7h 35m 42s`、末 10 均 Loss **`0.0027`**（最低 `0.002`） | `--inference.type=sync`<br>`--policy.n_action_steps=32`<br>`--policy.num_inference_steps=4`（`DDIM` 实时档）或 `8 / 16`（高精度档）<br>`--robot.max_relative_target=5` | 离线 6 回合（`035000`）：`DDIM d=4` **`22.43 ms`** / 手臂 MAE **`0.576°`** / 夹爪 `0.276%`；`d=8` `41.49 ms` / `0.531°` / `0.255%`；`d=16` `80.11 ms` / **`0.518°`** / `0.264%`；峰值显存仅 **`1.17 GiB`** | 已完成断点演进（`10k→35k` MAE `2.265°→0.518°`）、DDIM/DDPM 步数扫描、64 帧滚动接缝校验（最大跳变 `1.43°`）与 `lerobot_rollout` 解析校验，待接回硬件实测 |

---

## 3. 核心调优结论

1. **ACT**：在 `chunk_size=100` 下，`15` 步换块过频会打断轨迹，`30` 步会在盒上方松爪前重规划卡住，`60` 步（2 秒）能连贯走完抓取→搬运→松爪；`temporal_ensemble_coeff=0.01` 需每帧重推并加权平均，算力翻倍且削弱瞬间合爪力度。
2. **GR00T N1.5**：`16` 步整块切块抖动最小；原 `max_relative_target=3` 会在平伸重力下垂处（滞后约 `3.9°`）截断抬升，放宽至 `6` 并配合 `0.30/0.90/0.25` 三级平滑滤波可消除卡顿并压低跟踪滞后；`4` 步去噪在精度与 `~50 ms` 延迟间优于 `8` 步。
3. **π0.5**：大模型推理耗时远超 `33.3 ms` 帧周期，必须使用异步 **RTC** 取代 `sync` 才能跑满 `30/60 Hz`；`num_inference_steps=5` 同时在离线精度与速度上优于 `3` 步和 `10` 步。**Opt-v2** 进一步解决 4 项训练根因：
   - 冻结 SigLIP 视觉编码器（保护预训练泛化能力，且 `bs=8` 峰值显存 `34.2 GiB` 比 v1 `bs=4` 的 `41.5 GiB` 还低）；
   - 开启 5 项纯光度增强（亮度/对比度/饱和度/色调/锐度），刻意关闭 `RandomAffine` 防止像素-关节坐标错位；
   - 开启 `rtc_training_max_delay=10`，解锁原生低延迟 `--inference.rtc.mode=trained`（`89.4 ms` vs `guided` `101.3 ms`；若追求更平顺接缝，`guided` 仍可用且接缝跃变仅 `1.462°`）；
   - 扩充为 `bs=8 × 10,000` 步（`2.36` epochs）并完整走完余弦退火。
4. **Diffusion Policy**：`resize_shape=[240, 320]`（`crop_ratio=1.0`，避免随机裁切丢目标）+ `do_mask_loss_for_padding=true` + 5 项纯光度增强，在 `35k` 步（`32.99` epochs）后 6 回合离线手臂 MAE 持续从 `2.265°`（10k）降至 `0.518°`（35k）。推理端 `DDIM d=4` 仅 **`22.43 ms`**（低于 30 Hz 单帧预算，较 `DDPM 100` 步快 `21.8×`）且精度损失仅 `0.058°`；`n_action_steps=32` 在 64 帧滚动仿真中比 `16` 误差更低（`0.590°` vs `0.675°`）、块接缝最大跃变仅 `1.43°`。
5. **安全参数**：统一启用 `--robot.hold_position_on_connect=true`、`--robot.disable_torque_on_disconnect=false`（退出不断电失矩，`configs/soarm/chapter12_manual.yaml` 与全部实机命令均显式设为 `false`）与 `--return_to_initial_position=true`。**连接前请务必先将机械臂置于有支撑的安全姿态**（驱动连接初始化配置位置模式时会短暂切换舵机扭矩）。

---

## 4. 快速复现命令

### 4.1 应用 LeRobot 上游补丁
详见 [patches/UPSTREAM.md](patches/UPSTREAM.md)。

#### 环境搭建与上游依赖

先按补丁说明检出 `Seeed-Projects/lerobot@d490e472a5d1a207cfe0255caaaf74b6d66e4656`（LeRobot `0.7.1`），应用补丁并复制手动采集模块。下列 LeRobot 安装命令在该 `soarm-lerobot` 源码根目录执行。

1. **`soarm`（ACT、标定和采集）**：运行 `conda create -n soarm python=3.12 pip` 和 `conda activate soarm`。安装适合本机驱动的 CUDA 版 PyTorch，再运行 `python -m pip install -e '.[core_scripts,training,feetech]'`。ACT 指南记录了 `accelerate==1.15.0`，未记录原实验的 Python 和 PyTorch 精确版本；这里的 Python `3.12` 是搭建用版本。
2. **`pi05-soarm-env`（π0.5 v1 与 Opt-v2）**：用 `uv venv --seed --python 3.12.13 /path/to/pi05-soarm-env` 创建环境并激活。安装 `PyTorch 2.14.1+cu130` 后运行 `python -m pip install -e '.[core_scripts,training,feetech,pi]' 'transformers==5.22.2' 'av==15.1.0'`（LeRobot `0.7.1` 中 π0.5 对应的可选依赖名为 `pi`）。两版共用此环境，分别使用各自的训练配置和输出目录，底座模型为 `lerobot/pi05_base`。
3. **`diffusion-soarm-env`（Diffusion Policy）**：激活 `soarm` 后运行 `python -m venv --system-site-packages /path/to/diffusion-soarm-env`，继承其 Python、CUDA PyTorch 和已装的 LeRobot。运行 `/path/to/diffusion-soarm-env/bin/python -m pip install 'diffusers==0.39.0' 'regex==2026.12.23'`，将这两个依赖装入独立环境。
4. **`gr00t`（GR00T N1.5 服务端）**：克隆 `NVIDIA/Isaac-GR00T` 并检出 `4af2b62`（`n1.5-release`）。用 `conda create -n gr00t python=3.10.22 pip` 创建环境并激活。实验版本为 `PyTorch 2.5.1+cu124`、`torchvision 0.20.1+cu124`、CUDA `12.4`。从 CUDA 12.4 的 PyTorch 包索引安装对应版本，再在 GR00T 源码根目录运行 `python -m pip install --upgrade setuptools`、`python -m pip install -e '.[base]'` 和 `python -m pip install --no-build-isolation 'flash-attn==2.7.1.post4'`。[上游安装说明](https://github.com/NVIDIA/Isaac-GR00T/tree/4af2b622892f7dcb5aae5a3fb70bcb02dc217b96#installation-guide)
5. **`gr00t-client`（SO-101 真机客户端）**：用 `conda create -n gr00t-client --clone soarm` 复用已应用补丁的 LeRobot 环境和同一套 Python、PyTorch。激活后运行 `python -m pip install pyzmq msgpack`，再用该环境运行 `scripts/gr00t_so101_client.py`。客户端实验记录未锁定这两个包的版本。

#### 采集本地数据

复制 [双摄采集配置](configs/soarm/chapter12_manual.yaml)，填入本机设备路径和标定 ID。激活 `soarm` 后在本仓库根目录启动采集。

```bash
CONFIG_PATH="/path/to/chapter12_manual.yaml" \
  bash scripts/record_chapter12.sh --dataset.num_episodes=50
```

脚本默认将带时间戳的数据集写入仓库的 `datasets/`，repo ID 的前缀默认为 `local`。可用 `DATASET_PARENT` 和 `DATASET_OWNER` 覆盖。各模型的 `configs/*/train_config.json` 是占位符快照，训练前需按本机设置覆盖 `dataset.root`、`dataset.repo_id`、`output_dir` 等路径字段。GR00T N1.5 使用采集数据转换出的 LeRobot v2.1 副本。

### 4.2 π0.5 Opt-v2 真机推理（原生 `trained` RTC）
> 注意：
> - π0.5 权重约 `8.8 GB`，启动后需等待约 `60–65 秒` 加载完成才会显示 `/start` 提示。
> - 命令中的 `PATH` 需指向安装了匹配版本 `rerun` CLI 的 `soarm` Conda 环境 `bin` 目录（启动前可用 `command -v rerun && rerun --version` 预检）。
> - 硬件占位符说明：`/dev/serial/by-id/<YOUR_FOLLOWER_PORT>` 与 `/dev/v4l/by-path/<YOUR_EXTERNAL_CAM>`、`/dev/v4l/by-path/<YOUR_WRIST_CAM>` 仅需替换尖括号部分（与 `chapter12_manual.yaml` 及 HTML 指南对应）。

```bash
cd /path/to/soarm-lerobot && \
PATH="/path/to/miniconda3/envs/soarm/bin:$PATH" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/path/to/pi05-soarm-env/bin/python -u -m lerobot.scripts.lerobot_rollout \
  --strategy.type=base \
  --inference.type=rtc \
  --inference.rtc.mode=trained \
  --inference.rtc.execution_horizon=10 \
  --inference.queue_threshold=25 \
  --policy.path=/path/to/pi05_so101_pick_place_50_opt_v2/checkpoints/last/pretrained_model \
  --policy.n_action_steps=50 \
  --policy.num_inference_steps=5 \
  --interpolation_multiplier=2 \
  --device=cuda \
  --robot.type=so101_follower \
  --robot.port='/dev/serial/by-id/<YOUR_FOLLOWER_PORT>' \
  --robot.id='<YOUR_ROBOT_ID>' \
  --robot.hold_position_on_connect=true \
  --robot.disable_torque_on_disconnect=false \
  --robot.max_relative_target=6 \
  --robot.cameras='{external: {type: opencv, index_or_path: /dev/v4l/by-path/<YOUR_EXTERNAL_CAM>, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: /dev/v4l/by-path/<YOUR_WRIST_CAM>, width: 640, height: 480, fps: 30, fourcc: MJPG}}' \
  --task="Pick up the object and place it at the target" \
  --fps=30 --duration=35 --interactive=true \
  --return_to_initial_position=true \
  --display_data=true --display_mode=rerun --display_port=9877 --play_sounds=false
```

### 4.3 ACT、GR00T N1.5 与 Diffusion Policy 最优命令
- **ACT**：见 [docs/act-workflow-guide.html](docs/act-workflow-guide.html)（`--inference.type=sync --policy.n_action_steps=60 --robot.max_relative_target=5`）
- **GR00T N1.5**：见 [docs/gr00t-n15-workflow-guide.html](docs/gr00t-n15-workflow-guide.html)（服务端 `scripts/inference_service.py --denoising-steps 4`，客户端 `scripts/gr00t_so101_client.py --trial-horizons 16 --max-relative-target 6 --arm-smoothing 0.30 --arm-step-limit 0.90 --arm-acceleration-limit 0.25 --timeout 50`）
- **Diffusion Policy**：见 [docs/diffusion-workflow-guide.html](docs/diffusion-workflow-guide.html)（独立环境 `diffusion-soarm-env`，`--inference.type=sync --policy.n_action_steps=32 --policy.num_inference_steps=4 --robot.max_relative_target=5`）

---

## 5. 仓库目录结构

### 本地浏览 HTML 报告提示

在 GitHub 仓库页面直接点击 `.html` 只会显示源码。克隆仓库后，用本地浏览器打开 `docs/*.html`，即可浏览报告并访问其中的相对链接。

```text
so101-vla-benchmark/
├── README.md
├── LICENSE
├── NOTICE
├── .gitignore
├── assets/
│   └── dataset_setup_ep0_ep1.jpg        # 桌面抓放示教俯视示意图
├── scripts/
│   ├── gr00t_so101_client.py            # GR00T N1.5 SO-101 客户端（含平滑滤波与长行程安全回位）
│   ├── soarm_manual_record.py           # 手动示教录制辅助脚本
│   └── record_chapter12.sh              # 第 12 章示教录制启动脚本
├── configs/
│   ├── soarm/chapter12_manual.yaml      # 双摄与录制配置
│   ├── act/{config,train_config}.json
│   ├── gr00t-n15/config.json
│   ├── pi05-v1/{config,train_config}.json
│   ├── pi05-opt-v2/{config,train_config}.json
│   └── diffusion/{config,train_config}.json
├── patches/
│   ├── UPSTREAM.md                      # 上游仓库版本与补丁说明
│   └── soarm-lerobot-modifications.patch
├── docs/
│   ├── three-model-param-comparison.html # 三模型参数实测与原理解析总报告
│   ├── act-workflow-guide.html
│   ├── gr00t-n15-workflow-guide.html
│   ├── pi05-v1-workflow-guide.html
│   ├── pi05-opt-v2-workflow-guide.html
│   └── diffusion-workflow-guide.html
└── logs/                                # 精选轻量离线核验与真机对比日志（按模型隔离）
    ├── act/
    ├── gr00t-n15/
    ├── pi05-v1/
    ├── pi05-opt-v2/
    └── diffusion/
```
