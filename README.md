# G1 Humanoid Locomotion — MuJoCo + JAX + ROS2 Bridge

Locomotion policy training for the Unitree G1 robot in MuJoCo/MJX,
with a ROS2 bridge for control via `cmd_vel`.

## Project structure

```
ros2_ws/
└── src/g1_mujoco_bridge/        # ROS2 package (cmd_vel node)
    └── g1_mujoco_bridge/        # ROS2 package (cmd_vel node)
        ├── policy_server.py     # ZMQ server that runs the policy
        └── mujoco_bridge.py     # MuJoCo <-> ROS2 bridge + cmd_vel
```

## Conda environment setup (training + policy server)

```bash
conda create -n mujoco_env python=3.11
conda activate mujoco_env

# CUDA toolkit must already be installed system-wide (outside conda)
nvcc --version   # check CUDA 12.8+

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install mujoco "gymnasium[mujoco]" stable-baselines3
pip install "jax[cuda12]"
pip install mujoco_playground robot_descriptions
pip install pyzmq
```

Check GPU:
```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import jax; print(jax.devices())"
```

## Build the ROS2 package

Open a new terminal and deactivate the conda env.

```bash
cd ~/ros2_ws

# install pyzmq into the system Python used by ROS2 (NOT the conda env)
sudo apt install python3-zmq
# or: pip install pyzmq --break-system-packages

source /opt/ros/jazzy/setup.bash
colcon build --packages-select g1_mujoco_bridge
source install/setup.bash
```

## Visualize the trained policy (MuJoCo only, no ROS2)

```bash
conda activate mujoco_env
python scripts/visualize_policy.py
```

Edit `CKPT_PATH` in the script to point to your checkpoint.

Test the connection:
```bash
python3 -c "
import zmq, numpy as np, time
ctx = zmq.Context()
s = ctx.socket(zmq.PUB)
s.connect('tcp://localhost:5555')
time.sleep(0.5)  # needed to avoid ZMQ's 'slow joiner' issue
s.send(np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes())
print('Sent: [1.0, 0.0, 0.0]')
"
```

## Launching the full system

**Terminal 1 — Policy server (conda env, runs the policy + MuJoCo viewer)**
```bash
conda activate mujoco_env
python scripts/policy_server.py
```

**Terminal 2 — ROS2 bridge node**
```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 run g1_mujoco_bridge sim_bridge
```

**Terminal 3 — Sending commands**
```bash
ros2 topic pub --once /g1/cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 1.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

To stop the robot:
```bash
ros2 topic pub --once /g1/cmd_vel geometry_msgs/msg/Twist \
  "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"
```

## Startup order — checklist

1.  Policy server running (`socket.bind()` open) — **must start first**
2.  ROS2 bridge node running (`socket.connect()`)
3.  Command sent via `ros2 topic pub`

## Technical notes

- **ROS2 and conda do not share a Python environment**: `pyzmq` must be installed separately in both (conda env for the policy server, system Python for the ROS2 node).
- The ROS2 bridge uses an **internal timer** (50Hz, `ctrl_dt=0.02`) that continuously sends the last received command — no need to publish `cmd_vel` in a loop, a single command stays valid until a new message arrives.
- Default command when nobody is publishing: `[0, 0, 0]` (robot stays still) — safe default behavior.