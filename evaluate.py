import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["JAX_DEFAULT_MATMUL_PRECISION"] = "highest"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"

import argparse
import random
import sys

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from flash_rl.agents import create_agent
from flash_rl.envs import create_gpu_vec_env
from flash_rl.evaluation import evaluate


def run(args: argparse.Namespace) -> None:
    ###############################
    # configs
    ###############################

    config_path = args.config_path
    config_name = args.config_name
    overrides = args.overrides

    # eval resolver
    OmegaConf.register_new_resolver("eval", lambda s: eval(s))

    # initialize config
    hydra.initialize(version_base=None, config_path=config_path)
    cfg = hydra.compose(config_name=config_name, overrides=overrides)
    OmegaConf.resolve(cfg)

    record_episodes = cfg.env.callbacks.record_episodes
    assert cfg.agent_load_path is not None, "agent_load_path must be set to a saved checkpoint."

    ###############################
    # seeding / configuration
    ###############################

    # Set random seed
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    
    ###############################
    # env
    ###############################

    eval_env = create_gpu_vec_env(
        env_type=cfg.env.env_type,
        env_config=cfg.env.eval,
        callback_config=cfg.env.callbacks if record_episodes else None,
    )

    observation_space = eval_env.observation_space
    action_space = eval_env.action_space
    _, env_info = eval_env.reset()

    ###############################
    # agent
    ###############################

    agent = create_agent(
        observation_space=observation_space,
        action_space=action_space,
        env_info=env_info,
        cfg=cfg.agent,
    )

    # load model
    script_dir = os.path.dirname(os.path.abspath(sys.argv[0]))
    load_path = os.path.join(script_dir, cfg.agent_load_path)
    agent.load(load_path)

    ###############################
    # evaluate
    ###############################

    print(f"Evaluating {load_path} for {cfg.num_eval_episodes} episodes in {cfg.num_eval_envs} parallel environments")
    if record_episodes:
        print(f"Saving episodes to demos/{cfg.env.env_name}/rl")

    eval_info = evaluate(agent, eval_env, cfg.num_eval_episodes, cfg.env.env_type)
    eval_env.close()

    print(eval_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config_path", type=str, default="./configs")
    parser.add_argument("--config_name", type=str, default="flashSAC_base")
    parser.add_argument("--overrides", action="append", default=[])
    args = parser.parse_args()
    run(args)
