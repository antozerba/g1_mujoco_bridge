import os 
import zmq
import numpy as np
import jax
import mujoco
import mujoco.viewer
from mujoco_playground import registry
import flax.linen as nn
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from orbax import checkpoint as ocp
from ml_collections import config_dict

ENV_NAME = "G1JoystickFlatTerrain"

PACKAGE_DIR = os.path.dirname(os.path.dirname( os.path.abspath(__file__)))
CHECKPOINT_PATH = os.path.join(
    PACKAGE_DIR,
    "policy",
    "G1JoystickFlatTerrain-20260618-161017_JAXv2",
    "checkpoints",
    "000149094400",
)



# --- ZMQ ---
ctx = zmq.Context()
socket = ctx.socket(zmq.SUB)
socket.bind("tcp://*:5555")
socket.setsockopt(zmq.SUBSCRIBE, b"")

current_cmd = np.zeros(3, dtype=np.float32)

# ---- 6. Helper: inject command into observation ----
def make_obs_with_command(state, command):
    """Replace the command portion of obs['state'] with our desired command."""
    return {
        "state": state.obs["state"].at[COMMAND_SLICE].set(command),
        "privileged_state": state.obs["privileged_state"],
    }


def recv_cmd():
    global current_cmd
    try:
        msg = socket.recv(flags=zmq.NOBLOCK)
        current_cmd = np.frombuffer(msg, dtype=np.float32)
    except:
        pass
    return current_cmd

# Command position inside obs["state"]: after lin_vel(3)+ang_vel(3)+gravity(3)
COMMAND_SLICE = slice(9, 12)

# ---- 1. Load env ----
# env = registry.load(ENV_NAME, config_overrides={"impl": "jax"})
# 1. Ricrea il dizionario push_config completo, ma con enable=False
clean_push_config = config_dict.create(
    enable=False,                     # <-- Questo è quello che vuoi cambiare
    interval_range=[5.0, 10.0],       # <-- Mantiene i valori originali
    magnitude_range=[0.1, 2.0],       # <-- Mantiene i valori originali
)

# 2. Ricrea il dizionario noise_config completo, ma con level=0.0
clean_noise_config = config_dict.create(
    level=0.0,                        # <-- Questo è quello che vuoi cambiare
    scales=config_dict.create(
        joint_pos=0.03,
        joint_vel=1.5,
        gravity=0.05,
        linvel=0.1,
        gyro=0.2,
    ),
)

# 3. Carica l'env passando i dizionari completi
env = registry.load(
    ENV_NAME,
    config_overrides={
        "impl": "jax",
        "push_config": clean_push_config,
        # "noise_config": clean_noise_config,
    },
)



network_factory = ppo_networks.make_ppo_networks
ppo_network = network_factory(
    observation_size= env.observation_size,
    action_size=env.action_size,
    preprocess_observations_fn=running_statistics.normalize,
    policy_hidden_layer_sizes=(512, 256, 128),
    value_hidden_layer_sizes=(512, 256, 128),
    activation=nn.silu,
    policy_obs_key="state",
    value_obs_key="privileged_state",
)

# ---- 3. Carica parametri ----
ckptr = ocp.PyTreeCheckpointer()
params = ckptr.restore(CHECKPOINT_PATH)
normalizer_params, policy_params, value_params = params
 
# Orbax restituisce un dict plain; Brax si aspetta RunningStatisticsState
if isinstance(normalizer_params, dict):
    normalizer_params = running_statistics.RunningStatisticsState(
        count=normalizer_params["count"],
        mean=normalizer_params["mean"],
        summed_variance=normalizer_params["summed_variance"],
        std=normalizer_params["std"],
    )
 


# ---- 4. Crea funzione di inferenza ----
make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
inference_fn = make_inference_fn((normalizer_params, policy_params, value_params))
jit_inference_fn = jax.jit(inference_fn)

# ---- 5. JIT reset/step dell'ENV (non MuJoCo diretto) ----
jit_reset = jax.jit(env.reset)
jit_step = jax.jit(env.step)
 
# ---- 6. Loop con viewer ----
rng = jax.random.PRNGKey(0)
state = jit_reset(rng)


mj_model = env.mj_model
mj_data = mujoco.MjData(mj_model)


with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:

    while viewer.is_running():

        cmd = recv_cmd()
        rng, act_rng = jax.random.split(rng)

        obs = make_obs_with_command(state, cmd)
        action, _ = jit_inference_fn(obs, act_rng)

        state = jit_step(state, action)

        # sync
        mj_data.qpos[:] = state.data.qpos
        mj_data.qvel[:] = state.data.qvel
        mujoco.mj_forward(mj_model, mj_data)

        viewer.sync()