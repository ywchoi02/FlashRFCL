# FlashRFCL

Official implementation of

**FlashRFCL: Demonstration-Efficient Sparse Reward RL via Reverse-Forward Curriculum Learning in High-Throughput GPU Simulation**

[![PDF](https://img.shields.io/badge/PDF-arXiv-b31b1b.svg)](https://arxiv.org/abs/2611.36860)

[Yong Woo Choi](https://github.com/ywchoi02), [Stone Tao](https://stoneztao.com), [Henrik I. Christensen](https://hichristensen.com/) (UC San Diego)

## About

**FlashRFCL** learns robotic tasks from sparse rewards and as few as one demonstration. It combines:

- **Reverse-forward curriculum:** training starts from states along the demonstrations, then expands to the task's full initial state distribution.
- **Fast off-policy RL:** FlashSAC or FastTD3 serves as the base RL algorithm.
- **Demo-Stratified Sampling (DSS):** initial states are sampled with a bias toward those closer to the demonstrations.

FlashRFCL is currently tested only on ManiSkill. We also include a MuJoCo Playground environment as a reference for adding new simulators. RFCL is not yet supported there: it needs a per-environment `infos["success"]` and further changes to state resets. See [Code Details](#code-details) for what each component does and which ones to modify.

This codebase is built on [FlashSAC](https://github.com/Holiday-Robot/FlashSAC), which we recommend for standard RL on other benchmarks.

## Installation

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Pin Python Version

```bash
uv python pin 3.11.14
```

### 3. Install Dependencies

```bash
uv sync --extra <environment>
```

Available extras: `maniskill`, `mujoco-playground`

## Demonstrations

Download our ManiSkill demonstrations from [Hugging Face](https://huggingface.co/datasets/ywchoi02/FlashRFCL-demos) (about 450 MB) into the `demos/` folder:

```bash
uvx --from huggingface_hub hf download ywchoi02/FlashRFCL-demos --repo-type dataset --local-dir demos
```

To download a single task, add for example `--include "PickCube-v1/*"`. To save space, the demonstrations do not include observations, which are recomputed from the saved environment states when the dataset is loaded.

You can also generate your own from a trained policy (see [Evaluation](#evaluation)).

## Training

Train FlashRFCL on PickCube with one demonstration:

```bash
uv run python train.py \
    --config_name flashRFCL_base \
    --overrides env.env_name=PickCube-v1 \
    --overrides gamma=0.95 \
    --overrides env.curriculum.dataset.demo.dataset_path='demos/PickCube-v1/motionplanning/trajectory.none.pd_ee_delta_pose.physx_cpu.h5'
```

See [`scripts/`](scripts/) for example launch scripts.

## Evaluation

Checkpoint saving and loading work the same way as in FlashSAC; see the Checkpointing section of the [FlashSAC README](https://github.com/Holiday-Robot/FlashSAC).

Evaluate a trained policy with `evaluate.py`, using the same `--config_name` and `agent` override as in training. For example, for a policy trained with the default `flashSAC_base`:

```bash
uv run python evaluate.py \
    --overrides agent_load_path='models/.../step24400' \
    --overrides num_eval_envs=1024 \
    --overrides num_eval_episodes=1024 \
    --overrides env.env_name=UnitreeG1TransportBox-v1 \
    --overrides env.control_mode=pd_joint_delta_pos \
    --overrides agent.compile_mode=reduce-overhead
```

To save the evaluation episodes as demonstrations, enable `record_episodes`:

```bash
uv run python evaluate.py \
    --overrides agent_load_path='models/.../step24400' \
    --overrides num_eval_envs=1024 \
    --overrides num_eval_episodes=1024 \
    --overrides env.env_name=UnitreeG1TransportBox-v1 \
    --overrides env.control_mode=pd_joint_delta_pos \
    --overrides env.callbacks.record_episodes=true \
    --overrides env.callbacks.save_observations=true \
    --overrides agent.compile_mode=reduce-overhead
```

Demonstrations are saved to `demos/<env_name>/rl/`. Set `save_observations=false` to skip storing observations and recompute them when the dataset is loaded.

## Project structure

```
flash_rl/
  agents/       # Agent implementations (FlashSAC, FastTD3, random, wrappers)
  buffers/      # Replay buffer implementations
  common/       # Logger (wandb / tensorboard)
  curricula/    # Curriculum implementations
  data/         # Curriculum dataset (demos, initial states, DSS)
  envs/         # Environment wrappers (Gymnasium 1.1 API)
  evaluation.py # Evaluation and video recording
configs/           # Hydra configs (base, agent, env)
scripts/           # Launch scripts for FlashRFCL and FlashRLPD
train.py           # Training entry point
evaluate.py        # Evaluate a trained policy (and optionally collect demonstrations)
```

## Code Details

### Agent Wrappers

Curricula can differ in how they build the batch used for each agent update. For example, some mix demonstration data with online data. FlashSAC builds this batch inside the agent class, so we wrap the agent and override `_construct_batch()`. This keeps curriculum-specific logic out of the agents, and the same wrapper works with both FlashSAC and FastTD3.

- **`RFCLAgentWrapper`**: starts with half demonstration and half online data, and can reduce the demonstration share as demonstrations are solved (`rfcl.anneal_p_demo=true`). With `train_on_demo_actions=false`, it uses only online data. It also logs curriculum progress.
- **`RLPDAgentWrapper`**: always uses half demonstration and half online data (FlashRLPD baseline).

If a new curriculum needs a different batch, subclass `BaseAgentWrapper` and override `_construct_batch()`.

### Buffers

- **`DemoReplayBuffer`**: holds the demonstration transitions that the agent wrappers mix into each batch.
- **`StateStatsBuffer`**: tracks recent episode statistics (e.g., success rate) for each reset state, which the curriculum uses to decide where to reset next.

### Curriculum

We focus on state-reset curricula, which control the state each environment resets to. We define a curriculum as a stateful object that subclasses `Curriculum` and implements two methods:

- **`update_on_step(observations, rewards, terminations, truncations, infos)`**: called after every environment step. It updates the curriculum and returns the transition, optionally modified. For example, RFCL's dynamic episode time limits shorten the time limit for episodes that start partway through a demonstration.
- **`sample(reset_env_indices)`**: called when episodes end. It returns one index into the cached reset states for each environment being reset.

`ReverseForwardCurriculum` implements RFCL. It first resets to demonstration states, moving the start point backward as the success rate improves, then shifts to states from the task's initial state distribution as demonstrations are solved. The FlashRLPD baseline doesn't use a `Curriculum` object, since it only changes how training batches are built.

### Curriculum Dataset

`CurriculumDataset` caches the simulator states that environments can reset to, along with their observations. It is built once before training. For RFCL, it contains:

- **Demonstration states**: states along the demonstration trajectory, used by the reverse curriculum.
- **Initial states**: states sampled from the task's initial state distribution, used by the forward curriculum. With `use_dss=true`, half are chosen with DSS, which favors states close to the demonstrations' initial states.

`sample(indices, replace_mask)` returns the states and observations at the indices sampled from the curriculum. `replace_mask` marks the environments being reset, and is only needed for simulators that require fixed-size arrays, such as MuJoCo Playground (JAX).

### Envs

Each simulator is a subclass of `BaseVectorEnv`, which extends Gymnasium's `VectorEnv` with callbacks and support for resetting to saved simulator states. The simulator must not reset finished environments itself. `BaseVectorEnv` handles this explicitly, so a curriculum can choose the next start states before the reset happens.

Each simulator implements:

- **`_step()`**: advances the simulation by one step. RFCL also needs a per-environment boolean `infos["success"]`.
- **`_reset()`**: resets all environments.
- **`_autoreset()`**: resets only the finished environments, to the given states if any are provided. It also stores the last observations in `infos["final_obs"]`.
- **`env_indices`**: indices of all environments, used to find which ones to reset.
- **`get_env_states()`**: returns the current simulator states.
- The remaining abstract members: `num_envs`, `device`, `render()` and `close()`.

**Callbacks** add behavior without changing the simulator code. Each one subclasses `VectorEnvCallback` and overrides any of `before_step`, `after_step`, `before_reset` and `after_reset`:

- **`CurriculumCallback`**: updates the curriculum after each step and selects the next reset states.
- **`RecordMetricsCallback`**: tracks episode metrics such as success rate.
- **`RecordEpisodeCallback`**: saves trajectories as demonstrations (used by `evaluate.py`).

See the docstrings in `flash_rl/envs/vector_env.py` for the full step and reset lifecycle.

To register a new simulator, add it to `flash_rl/envs/__init__.py`, and add an env config in `configs/env/`. For curricula, also add a `CurriculumDataset` subclass in `flash_rl/data/factory.py`.

## Citation

```bibtex
@misc{choi2026flashrfcl,
      title={FlashRFCL: Demonstration-Efficient Sparse Reward RL via Reverse-Forward Curriculum Learning in High-Throughput GPU Simulation}, 
      author={Yong Woo Choi and Stone Tao and Henrik I. Christensen},
      year={2026},
      eprint={2611.36860},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.36860}, 
}
```

## Acknowledgments

This codebase is built on [FlashSAC](https://github.com/Holiday-Robot/FlashSAC). We also use or adapt code from [RFCL](https://github.com/StoneT2000/rfcl), [FastTD3](https://github.com/younggyoseo/FastTD3), and [ManiSkill](https://github.com/haosulab/ManiSkill).

## License

Released under the MIT License. See [LICENSE](LICENSE). Code adapted from other projects keeps its original license, included in [`licenses/`](licenses/): ManiSkill (Apache-2.0), FastTD3 (MIT), and RFCL (MIT).
