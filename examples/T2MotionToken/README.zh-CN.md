# Booster T2 Motion-Token

[English](README.md) | 简体中文

本示例为上游 Isaac-GR00T 增加 T2 模态配置和 Portal token adapter。

## 示例视频

以下视频均以 **1× 原速（未加速）** 播放。

表格使用低帧率、原速 GIF 预览，不依赖内嵌视频播放器。点击预览图或「查看/下载 MP4」可访问原始视频。

| 任务 | 播放速度 | 动图预览与原始视频 |
| --- | --- | --- |
| 拾取床上的绿色玩具，走到篮子前并把玩具放进篮子。 | 1× 原速（未加速） | [![拾取绿色玩具并放进篮子](../../media/booster-t2-pick-up-green-toy.gif)](../../media/booster-t2-pick-up-green-toy.mp4) · [查看/下载 MP4](../../media/booster-t2-pick-up-green-toy.mp4) |
| 拾取床上的黄色玩具，并放进篮子。 | 1× 原速（未加速） | [![拾取黄色玩具并放进篮子](../../media/booster-t2-pick-up-yellow-toy.gif)](../../media/booster-t2-pick-up-yellow-toy.mp4) · [查看/下载 MP4](../../media/booster-t2-pick-up-yellow-toy.mp4) |
| 拉紧床单。 | 1× 原速（未加速） | [![拉紧床单](../../media/booster-t2-pull-bedsheet-taut.gif)](../../media/booster-t2-pull-bedsheet-taut.mp4) · [查看/下载 MP4](../../media/booster-t2-pull-bedsheet-taut.mp4) |

## 数据采集

通过遥操作采集自己的 T2 示教数据，并转换为 GR00T 兼容的 LeRobot 格式。采集和转换工具见 [Booster 全身遥操作仓库](https://gitee.com/booster_robotics/booster_whole_body_teleoperation.git)。

**数据采集和部署必须使用同一个机器人侧运控 policy。**

LeRobot 数据格式可参考 [示例数据集](https://huggingface.co/datasets/BoosterRobotics/Isaac-GR00T-Booster-T2-Hello-World-Data)。

## 微调

使用自己采集并转换好的 LeRobot 数据集微调 GR00T N1.7 基座模型。在仓库根目录运行以下命令，并按环境调整路径和训练参数。

示例使用三个 RGB 视角（`ego_view`、`wrist_left`、`wrist_right`）、机器人与末端执行器状态，以及 40 帧未来动作。每帧包含 64 维 motion token，左右两侧各使用 6 维 Revo2 动作或 1 维 EG2 夹爪动作。示例启用 training-time RTC，最大延迟为 8 帧。

Revo2 使用 `NEW_EMBODIMENT`，EG2 使用 `BOOSTER_T2_MOTION_TOKEN_EG2`。两个配置都读取左右两侧实测的位置、速度和力矩。如果导出数据带有有效位，训练会在归一化后将无效状态字段置零，并在动作损失中屏蔽无效指令。

```bash
USE_WANDB=0 \
bash examples/finetune.sh \
  --base-model-path /path/to/GR00T-N1.7-3B \
  --dataset-path /path/to/your/t2_lerobot_dataset \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path examples/T2MotionToken/t2_motion_token_config.py \
  --output-dir outputs/t2_motion_token \
  --state-dropout-prob 0 \
  -- \
  --use_training_time_rtc \
  --rtc_max_delay 8
```

混训时，将上方命令中的参数替换为 `--dataset-path /path/to/revo2:/path/to/eg2` 和 `--embodiment-tag NEW_EMBODIMENT,BOOSTER_T2_MOTION_TOKEN_EG2`，标签顺序与数据集顺序一致。混训 checkpoint 共享 backbone 和扩散模型，两种硬件各自使用独立的投影层和归一化统计。用于同一机器人侧解码器的各数据集应使用一致的 motion token 表示。

## 部署

运控 ONNX 必须与数据采集时使用的版本一致。

### 服务器部署

服务器部署流程见 [Booster 全身遥操作仓库](https://gitee.com/booster_robotics/booster_whole_body_teleoperation)。机器人启动脚本通过 ROS 自动识别 Revo2 或 EG2。使用 EG2 checkpoint 时，在 GR00T 会话设置 `T2_GR00T_EMBODIMENT=BOOSTER_T2_MOTION_TOKEN_EG2`。Revo2 使用默认的 embodiment。

### T2 板端 Jetson Thor

此方式下，GR00T 推理和运控都在 T2 板端运行。
在装有 JetPack 7.2、`uv` 和 `tmux` 的 Thor 上，从 GR00T 仓库根目录运行以下命令。
安装脚本只需运行一次，每次打开新终端时激活环境。
将 `T2_TELEOP_ROOT` 设为遥操作仓库的本地目录，将 `T2_GR00T_MODEL` 设为微调产出的 checkpoint 目录。
在 GR00T 部署会话和运控部署会话设置相同的长随机密钥 `T2_WEB_CONTROL_TOKEN`，以启用网页控制。

```bash
bash scripts/deployment/thor/install_inference_deps.sh

source .venv-inference/bin/activate
source scripts/activate_thor.sh
export T2_GR00T_PYTHON="$PWD/.venv-inference/bin/python"
export T2_TELEOP_ROOT="/path/to/booster_whole_body_teleoperation"
export T2_GR00T_MODEL="/path/to/finetuned_t2_checkpoint"
export T2_WEB_CONTROL_TOKEN="<shared_random_secret>"
bash scripts/deployment/start_t2_motion_token.sh "127.0.0.1" "<task_instruction>"
```

启动 GR00T 后，参照遥操作仓库的说明启动运控，将 `SERVER_IP` 设为 `127.0.0.1`。使用 EG2 时沿用上面的设置。
打开 `http://<robot_ip>:8090/` 并选择采集数据时使用的运控模型。
Thor 默认仅运行推理。需要构建时，TensorRT 根据首个相机观测构建并验证引擎，后续启动复用已验证的缓存。
如果本地缺少 backbone 或 processor 资源，可设置 `T2_GR00T_OFFLINE=0` 以下载所需资源。
[Thor 详细部署说明](../../scripts/deployment/README.md#minimal-online-inference-tensorrt-included)
