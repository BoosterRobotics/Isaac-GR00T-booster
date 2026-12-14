# T2 Text-to-Motion Web Service

用于启动以下 checkpoint 的本地 Text-to-Motion 网页服务：

```text
checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_physics_aux_smooth_l1_from_groot_8gpu/checkpoint-500000
```

服务默认只做本地 MuJoCo/运动学预览，不连接机器人硬件。

## 启动

在仓库根目录执行：

```bash
cd /home/ubuntu/projects/Isaac-GR00T

tmux kill-session -t t2_t2m_web 2>/dev/null || true
tmux new-session -d -s t2_t2m_web -c "$PWD"
tmux send-keys -t t2_t2m_web:0 \
  "/home/ubuntu/projects/Isaac-GR00T/.venv/bin/python \
  scripts/deployment/t2_text_to_motion_web.py \
  --model-path checkpoints/t2_motion_command_t2m_bones_seed_clean_dq1_physics_aux_smooth_l1_from_groot_8gpu/checkpoint-500000 \
  --mjcf-path /home/ubuntu/projects/IM_retargeter/assets/booster_t2_v1p2/T2_v1p2_31dof.xml \
  --controller-onnx checkpoints/2026-08-14_19-30-55_t2_f10d1a1_seed-v1-v3_eqd_large-dr_16kX8_exp13-5_s11_model_82400.t2-eqds-contract-v2.onnx \
  --controller-python /home/ubuntu/projects/unidentified-flying-objects/.venv/bin/python \
  --gr00t-state-source mujoco \
  --gr00t-velocity-source difference \
  --no-action-output-clip \
  --actuator-delay-mode none \
  --no-native-mujoco-window \
  --host 127.0.0.1 \
  --port 7860" Enter
```

浏览器打开：<http://127.0.0.1:7860/>

如果服务运行在远程服务器，在本地建立 SSH 隧道：

```bash
ssh -L 7860:127.0.0.1:7860 ubuntu@SERVER_IP
```

然后访问 <http://127.0.0.1:7860/>。

## 检查状态

```bash
curl -sS http://127.0.0.1:7860/api/status | jq
tmux capture-pane -pt t2_t2m_web:0 -S -80
ss -ltnp | rg ':7860'
```

状态中的 `model_path` 应包含上述 `physics_aux_smooth_l1_from_groot_8gpu/checkpoint-500000`。

## 停止服务

```bash
tmux send-keys -t t2_t2m_web:0 C-c
tmux kill-session -t t2_t2m_web
```

若服务器有图形显示并希望打开 MuJoCo 原生窗口，可移除启动命令中的
`--no-native-mujoco-window`。
