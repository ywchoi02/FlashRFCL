#!/bin/bash
##################################################################################
# FlashRFCL on ManiSkill (GPU Simulator)
#
# To use FastTD3 instead of FlashSAC as the base RL algorithm:
#   bash scripts/run_flashrfcl.sh --overrides agent=fastTD3_demo
# FastTD3 hyperparameters (e.g., agent.weight_decay, agent.use_cdq) are not tuned
# for these tasks and likely need tuning for best performance.
##################################################################################

# env_name                         control_mode        gamma  n_step  demo_source     sim_backend
env_names=(
    "AnymalC-Reach-v1              pd_joint_delta_pos  0.99   3       rl              physx_cuda"
    "LiftPegUpright-v1             pd_ee_delta_pose    0.95   3       rl              physx_cuda"
    "PegInsertionSide-v1           pd_ee_delta_pose    0.99   3       motionplanning  physx_cpu"
    "PickCube-v1                   pd_ee_delta_pose    0.95   3       motionplanning  physx_cpu"
    "PlaceSphere-v1                pd_ee_delta_pose    0.95   3       rl              physx_cuda"
    "PokeCube-v1                   pd_ee_delta_pose    0.99   3       rl              physx_cuda"
    "PullCube-v1                   pd_ee_delta_pose    0.95   3       rl              physx_cuda"
    "PullCubeTool-v1               pd_ee_delta_pose    0.99   3       motionplanning  physx_cpu"
    "PushCube-v1                   pd_ee_delta_pose    0.99   1       rl              physx_cuda"
    "PushT-v1                      pd_ee_delta_pose    0.99   3       rl              physx_cuda"
    "RollBall-v1                   pd_ee_delta_pose    0.95   3       rl              physx_cuda"
    "StackCube-v1                  pd_ee_delta_pose    0.95   1       motionplanning  physx_cpu"
    "UnitreeG1PlaceAppleInBowl-v1  pd_joint_delta_pos  0.99   3       rl              physx_cuda"
    "UnitreeG1TransportBox-v1      pd_joint_delta_pos  0.99   1       rl              physx_cuda"
)
seeds=( 0 1000 2000 3000 4000 )

for seed in "${seeds[@]}"; do
    for task in "${env_names[@]}"; do
        read -r env_name control_mode gamma n_step demo_source sim_backend <<< "$task"

        num_env_steps=20000768
        num_train_envs=1024
        # With 1024 envs, this task can overflow PhysX's GPU collision stack
        # ("PxGpuDynamicsMemoryConfig::collisionStackSize buffer overflow detected").
        # Using fewer envs stabilized training. num_env_steps is scaled to keep the same number of interaction steps.
        if [[ "$env_name" == "UnitreeG1PlaceAppleInBowl-v1" ]]; then
            num_env_steps=5000192
            num_train_envs=256
        fi

        echo "$env_name, $seed"
        uv run python train.py \
            --config_name flashRFCL_base \
            --overrides seed=${seed} \
            --overrides num_env_steps=${num_env_steps} \
            --overrides env.env_name=${env_name} \
            --overrides num_train_envs=${num_train_envs} \
            --overrides env.control_mode=${control_mode} \
            --overrides gamma=${gamma} \
            --overrides n_step=${n_step} \
            --overrides env.curriculum.dataset.demo.dataset_path="demos/${env_name}/${demo_source}/trajectory.none.${control_mode}.${sim_backend}.h5" \
            "$@"
    done
done
