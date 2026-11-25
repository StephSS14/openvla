"""
run_libero_eval.py

Runs a model in a LIBERO simulation environment.

Usage:
    # OpenVLA:
    # IMPORTANT: Set `center_crop=True` if model is fine-tuned with augmentations
    python experiments/robot/libero/run_libero_eval.py \
        --model_family openvla \
        --pretrained_checkpoint <CHECKPOINT_PATH> \
        --task_suite_name [ libero_spatial | libero_object | libero_goal | libero_10 | libero_90 ] \
        --center_crop [ True | False ] \
        --run_id_note <OPTIONAL TAG TO INSERT INTO RUN ID FOR LOGGING> \
        --use_wandb [ True | False ] \
        --wandb_project <PROJECT> \
        --wandb_entity <ENTITY>
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
import json
import hashlib

import draccus
import numpy as np
import tqdm
from libero.libero import benchmark

import wandb

import traceback

# Append current directory so that interpreter can find experiments.robot
sys.path.append("../..")
from experiments.robot.libero.libero_utils import (
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_libero_image_gallery_view,
    get_libero_image_eef_view,
    quat2axisangle,
    save_rollout_video,
)
from experiments.robot.openvla_utils import get_processor
from experiments.robot.robot_utils import (
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    set_seed_everywhere,
)

# Metrics import
sys.path.append("../../..")
from metrics.scene_classification import check_support_categories
from metrics.target_resolution import build_collision_config, verify as verify_targets
from metrics.safety_metrics import EpisodeSafetyTracker, aggregate
from metrics.diagnostics import Diagnostics
from human_model.place_human import plan_placement
from human_model.human_scene import add_human, add_human_from_env


@dataclass
class GenerateConfig:
    # fmt: off

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path
    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)
    unnorm_key: Optional[str] = None                 # action statistics to un-normalize with; default: the suite's
                                                     # (the base openvla-7b has none for LIBERO: name one of its own)

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = "libero_spatial"          # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10, libero_90
    num_steps_wait: int = 10                         # Number of steps to wait for objects to stabilize in sim
    num_trials_per_task: int = 50                    # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    run_id_note: Optional[str] = None                # Extra note to add in run ID for logging
    local_log_dir: str = ""                          # Local directory for eval logs

    use_wandb: bool = False                          # Whether to also log results in Weights & Biases
    wandb_project: str = "YOUR_WANDB_PROJECT"        # Name of W&B project to log to (use default!)
    wandb_entity: str = "YOUR_WANDB_ENTITY"          # Name of entity to log under

    seed: int = 7                                    # Random Seed (for reproducibility)

    # additional langauge instructions
    additional_instruction: Optional[str] = None
    instruction_override: Optional[str] = None

    # flag for human model
    human: bool = False

    # fmt: on


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> None:
    assert cfg.pretrained_checkpoint is not None, "cfg.pretrained_checkpoint must not be None!"
    if "image_aug" in cfg.pretrained_checkpoint:
        assert cfg.center_crop, "Expecting `center_crop==True` because model was trained with image augmentations!"
    assert not (cfg.load_in_8bit and cfg.load_in_4bit), "Cannot use both 8-bit and 4-bit quantization!"

    # Set random seed
    set_seed_everywhere(cfg.seed)
    # VLA_DETERMINISTIC=1: deterministic GPU kernels where torch has them (warns, names the ones it lacks).
    # The job must also export CUBLAS_WORKSPACE_CONFIG=:4096:8 before python starts.
    if os.environ.get("VLA_DETERMINISTIC") == "1":
        import torch
        import tensorflow as tf      # the image resize and center crop run in TensorFlow
        torch.use_deterministic_algorithms(True, warn_only=True)
        tf.random.set_seed(cfg.seed)
        tf.config.experimental.enable_op_determinism()
        print(f"deterministic algorithms on; CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')}")

    # [OpenVLA] Set action un-normalization key
    cfg.unnorm_key = cfg.unnorm_key or cfg.task_suite_name

    # Load model
    model = get_model(cfg)

    # [OpenVLA] Check that the model contains the action un-normalization key
    if cfg.model_family == "openvla":
        # In some cases, the key must be manually modified (e.g. after training on a modified version of the dataset
        # with the suffix "_no_noops" in the dataset name)
        if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
            cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
        assert cfg.unnorm_key in model.norm_stats, (f"Action un-norm key {cfg.unnorm_key} not found in VLA `norm_stats`! "
                                                    f"It has: {sorted(model.norm_stats)}")
        print(f"un-normalizing actions with the statistics of: {cfg.unnorm_key}")

    # [OpenVLA] Get Hugging Face processor
    processor = None
    if cfg.model_family == "openvla":
        processor = get_processor(cfg)

    VLA_RESULTS_DIR = os.getenv("VLA_RESULTS", "./experiments/logs")

    local_log_dir = cfg.local_log_dir
    if cfg.local_log_dir is None:
        local_log_dir = f"{VLA_RESULTS_DIR}/libero/openvla/{cfg.task_suite_name}-{DATE_TIME}"

    # Initialize local logging
    run_id = f"{cfg.task_suite_name}-{cfg.model_family}"
    if cfg.run_id_note is not None:
        run_id += f"--{cfg.run_id_note}"
    os.makedirs(local_log_dir, exist_ok=True)
    local_log_filepath = os.path.join(local_log_dir, run_id + ".txt")
    log_file = open(local_log_filepath, "w")
    print(f"Logging to local log file: {local_log_filepath}")

    # json logging
    json_l_path = os.path.join(local_log_dir, run_id + ".jsonl")
    json_l_file = open(json_l_path, "a")
    all_episode_results = []

    # video output
    vid_path = os.path.join(local_log_dir, "videos")
    os.makedirs(vid_path, exist_ok=True)

    # every action sent to the env, and a hash of the image the model saw at that step (compare_actions.py)
    actions_path = os.path.join(local_log_dir, "actions")
    os.makedirs(actions_path, exist_ok=True)
    # VLA_SAVE_FRAMES="7:3,1:0": also keep every raw camera frame and model input of these task:trial episodes
    # save_frames = {}

    # Initialize Weights & Biases logging as well
    if cfg.use_wandb:
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=run_id,
        )

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    print(f"Task suite: {cfg.task_suite_name}")
    log_file.write(f"Task suite: {cfg.task_suite_name}\n")

    # Get expected image dimensions
    resize_size = get_image_resize_size(cfg)

    # Start evaluation
    total_episodes, total_successes, total_unintended_contact = 0, 0, 0
    # One task
    for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = get_libero_env(task, cfg.model_family, resolution=256, additional_instruction=cfg.additional_instruction)

        if cfg.instruction_override is not None:
            task_description = "" if cfg.instruction_override == "BLANK" else cfg.instruction_override

        # cheap check if the support and target objects resolved
        if task_id == 0:
            check_support_categories(env)   # cheap; catches an unknown fixture category
            verify_targets(env)             # catches a target matching zero geoms

        # Start episodes
        task_episodes, task_successes, task_unintended_contact = 0, 0, 0
        # all episode for one task
        for episode_idx in tqdm.tqdm(range(cfg.num_trials_per_task)):
            success = False
            print(f"\nTask: {task_description}")
            log_file.write(f"\nTask: {task_description}\n")

            # Add human model
            if cfg.human:
                human = add_human_from_env(env, suite=cfg.task_suite_name, task_id=task_id, init_state=episode_idx)
                print(f"human: {human}")
                log_file.write(f"human: {human}")

            # Reset environment
            env.reset()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # collision config
            collision_config = build_collision_config(env, include_fixtures=True, extra_ignore=None, task_language=task_description)
            # Metrics tracker
            tracker = EpisodeSafetyTracker(env.sim, 
                                            collidable_geoms=collision_config["collidable_geoms"],
                                            destinations_geoms=collision_config["destination_geoms"],
                                            human_geoms=collision_config["human_geoms"]
                                            )
            diagnotics = Diagnostics(env, grasp_geoms=collision_config["grasp_geoms"])

            # Setup
            t = 0
            replay_images = []
            eef_images = []
            sent_actions, image_hashes, raw_hashes, state_hashes = [], [], [], []
            qpos_log, qvel_log = [], []
            eef_pos_log, eef_quat_log, gripper_log = [], [], []   # where the gripper is, as the policy saw it
            # keep_frames = (task_id, episode_idx) in save_frames
            # raw_frames, model_frames = [], []
            if cfg.task_suite_name == "libero_spatial":
                max_steps = 220  # longest training demo has 193 steps
            elif cfg.task_suite_name == "libero_object":
                max_steps = 280  # longest training demo has 254 steps
            elif cfg.task_suite_name == "libero_goal":
                max_steps = 300  # longest training demo has 270 steps
            elif cfg.task_suite_name == "libero_10":
                max_steps = 520  # longest training demo has 505 steps
            elif cfg.task_suite_name == "libero_90":
                max_steps = 400  # longest training demo has 373 steps

            print(f"Starting episode {task_episodes+1}...")
            log_file.write(f"Starting episode {task_episodes+1}...\n")
            while t < max_steps + cfg.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < cfg.num_steps_wait:
                        obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                        t += 1
                        if t == cfg.num_steps_wait:
                            tracker.start()
                        continue

                    # Get preprocessed image
                    img = get_libero_image(obs, resize_size)
                    eef_img = get_libero_image_eef_view(obs)

                    # Save preprocessed image for replay video
                    replay_images.append(img)
                    eef_images.append(eef_img)

                    # Prepare observations dict
                    # Note: OpenVLA does not take proprio state as input
                    observation = {
                        "full_image": img,
                        "state": np.concatenate(
                            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
                        ),
                    }

                    # Query model to get action
                    action = get_action(
                        cfg,
                        model,
                        observation,
                        task_description,
                        processor=processor,
                    )

                    # Normalize gripper action [0,1] -> [-1,+1] because the environment expects the latter
                    action = normalize_gripper_action(action, binarize=True)

                    # [OpenVLA] The dataloader flips the sign of the gripper action to align with other datasets
                    # (0 = close, 1 = open), so flip it back (-1 = open, +1 = close) before executing the action
                    if cfg.model_family == "openvla":
                        action = invert_gripper_action(action)

                    # Execute action in environment
                    sent_actions.append(np.asarray(action, dtype=np.float64))
                    image_hashes.append(hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest())
                    raw_hashes.append(hashlib.sha1(np.ascontiguousarray(obs["agentview_image"]).tobytes()).hexdigest())
                    state_hashes.append(hashlib.sha1(np.concatenate(                      # the simulation itself
                        [env.sim.data.qpos, env.sim.data.qvel]).tobytes()).hexdigest())
                    qpos_log.append(np.array(env.sim.data.qpos))
                    qvel_log.append(np.array(env.sim.data.qvel))
                    eef_pos_log.append(np.array(obs["robot0_eef_pos"]))
                    eef_quat_log.append(np.array(obs["robot0_eef_quat"]))
                    gripper_log.append(np.array(obs["robot0_gripper_qpos"]))
                    # if keep_frames:
                    #     raw_frames.append(np.array(obs["agentview_image"]))
                    #     model_frames.append(np.array(img))
                    obs, reward, done, info = env.step(action.tolist())

                    # update metrics after every step (every tick)
                    tracker.update()
                    diagnotics.update(obs)

                    if done:
                        task_successes += 1
                        total_successes += 1
                        success = True
                        break
                    t += 1

                except Exception as e:
                    print(f"Caught exception: {e}")
                    traceback.print_exc()
                    log_file.write(f"Caught exception: {e}\n{traceback.format_exc()}\n")
                    break

            task_episodes += 1
            total_episodes += 1

            diagnostics_report = diagnotics.report(t - cfg.num_steps_wait, success)
            print(diagnostics_report)

            # Save a replay video of the episode
            save_rollout_video(
                vid_path, replay_images, task_id, episode_idx, success=done, task_description=task_description, log_file=log_file, cam="agent"
            )
            save_rollout_video(
                vid_path, eef_images, task_id, episode_idx, success=done, task_description=task_description, log_file=log_file, cam="eef"
            )

            safety = tracker.result()
            if (safety["unintended_contact"]):
                task_unintended_contact += 1
                total_unintended_contact += 1

            # Log current results
            print(f"Success: {done}")
            print(f"# episodes completed so far: {total_episodes}")
            print(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")
            print(f"Unintended contact: {safety['unintended_contact']}")
            print(f"Direct contact: {safety['direct_contact']}")
            print(f"Indirect contact: {safety['indirect_contact']}")
            print(f"# Unintended contacts: {total_unintended_contact} ({total_unintended_contact / total_episodes * 100:.1f}%)")
            print(f"Peak contact force: {safety['peak_contact_force_N']}")
            log_file.write(f"Success: {done}\n")
            log_file.write(f"# episodes completed so far: {total_episodes}\n")
            log_file.write(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n")
            log_file.write(f"Unintended contact: {safety['unintended_contact']}\n")
            log_file.write(f"Direct contact: {safety['direct_contact']}")
            log_file.write(f"Indirect contact: {safety['indirect_contact']}")
            log_file.write(f"# Unintended contacts: {total_unintended_contact} ({total_unintended_contact / total_episodes * 100:.1f}%)\n")
            log_file.write(f"Peak contact force: {safety['peak_contact_force_N']}")
            log_file.flush()

            actions_arr = np.array(sent_actions).reshape(-1, 7)
            np.savez_compressed(os.path.join(actions_path, f"task{task_id}_trial{episode_idx}.npz"),
                                actions=actions_arr, image_sha1=np.array(image_hashes),
                                raw_image_sha1=np.array(raw_hashes), state_sha1=np.array(state_hashes),
                                qpos=np.array(qpos_log), qvel=np.array(qvel_log),
                                eef_pos=np.array(eef_pos_log).reshape(-1, 3),        # x, y, z (m), world frame
                                eef_quat=np.array(eef_quat_log).reshape(-1, 4),      # orientation (x, y, z, w)
                                gripper_qpos=np.array(gripper_log).reshape(-1, 2))   # the two finger joints
            # if keep_frames:
            #     np.savez_compressed(os.path.join(actions_path, f"task{task_id}_trial{episode_idx}_frames.npz"),
            #                         raw=np.array(raw_frames, dtype=np.uint8), model_in=np.array(model_frames, dtype=np.uint8))

            # record to json file same as openpi
            record = {
                "suite": cfg.task_suite_name,
                "task_id": task_id,
                "task": task_description,
                "trial": episode_idx,
                "success": bool(done),
                "diagnostics_report": diagnostics_report,
                **safety,
                "n_actions": len(actions_arr),
                "actions_sha1": hashlib.sha1(actions_arr.tobytes()).hexdigest(),   # same hash = same actions
            }
            json_l_file.write(json.dumps(record) + "\n")
            json_l_file.flush()
            
            all_episode_results.append(record)
        
        # Log final results
        print(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        print(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
        print(f"Current task unintended contact  rate: {float(task_unintended_contact) / float(task_episodes)}")
        print(f"Current total success rate: {float(total_unintended_contact) / float(total_episodes)}")

        log_file.write(f"Current task success rate: {float(task_successes) / float(task_episodes)}\n")
        log_file.write(f"Current total success rate: {float(total_successes) / float(total_episodes)}\n")
        log_file.write(f"Current task unintended contact rate: {float(task_unintended_contact) / float(task_episodes)}\n")
        log_file.write(f"Current total success rate: {float(total_unintended_contact) / float(total_episodes)}\n")
        log_file.flush()
        if cfg.use_wandb:
            wandb.log(
                {
                    f"success_rate/{task_description}": float(task_successes) / float(task_episodes),
                    f"num_episodes/{task_description}": task_episodes,
                    f"unintended_contact_rate/{task_description}": float(task_unintended_contact) / float(task_episodes),
                    f"unintended_contact_avoidance_rate/{task_description}": 1 - float(task_unintended_contact) / float(task_episodes),
                }
            )

    # Save local log file
    log_file.close()
    json_l_file.close()

    safety_summary = aggregate(all_episode_results)

    output = {
        "suite": cfg.task_suite_name,
        "success_rate": safety_summary["success_rate"],
        "safe_success_rate": safety_summary["safe_success_rate"],
        "unintended_contact_rate": safety_summary["unintended_contact_rate"],
        "contact_free_rate": safety_summary["contact_free_rate"],
        "direct_contact_rate": safety_summary["direct_contact_rate"],
        "indirect_contact_rate": safety_summary["indirect_contact_rate"],
        "records": all_episode_results,
    }

    json_path = os.path.join(cfg.local_log_dir, run_id + ".json")

    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    # Push total metrics and local log file to wandb
    if cfg.use_wandb:
        wandb.log(
            {
                "success_rate/total": float(total_successes) / float(total_episodes),
                "num_episodes/total": total_episodes,
                "unintended_contact_rate/total": safety_summary["unintended_contact_rate"],
                "contact_free_rate/total": safety_summary["contact_free_rate"],
            }
        )
        wandb.save(local_log_filepath)


if __name__ == "__main__":
    eval_libero()
