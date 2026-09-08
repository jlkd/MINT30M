#!/usr/bin/env python
"""Resumable, explicit-init-state LIBERO evaluation for MINT-Light/MINT-30M."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OVERLAY = PROJECT_ROOT / "eval_runtime" / "overlay"
POLICY_DIR = PROJECT_ROOT / "models" / "MINT-light-libero-130"
TOKENIZER_FILE = PROJECT_ROOT / "models" / "MINT-tokenizer-libero-130" / "ms_vqvae.pth"
RUNTIME_CONFIG = PROJECT_ROOT / "eval_runtime" / "policy_config"
SIGLIP_SNAPSHOT = (
    PROJECT_ROOT
    / "models"
    / "huggingface-cache"
    / "models--google--siglip2-so400m-patch14-224"
    / "snapshots"
    / "78e403963a4f6a3640d07803284752326fdf4edf"
)

# These must be set before importing LIBERO, MuJoCo, Transformers, or LeRobot.
os.environ.setdefault("LIBERO_CONFIG_PATH", str(PROJECT_ROOT / "eval_runtime" / "libero_config"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/mint30m-numba")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mint30m-matplotlib")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / "models" / "huggingface-cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(OVERLAY))

import gymnasium as gym
import numpy as np
import torch

# Import explicitly instead of scanning the base venv's older MINT-4B plugin.
import lerobot_policy_mint_light  # noqa: F401
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.libero import LiberoEnv, _get_suite, get_task_init_states
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts import lerobot_eval as lerobot_eval_module
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging
from lerobot_policy_mint_light.backbones import LanguageEncoder


DEFAULT_SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
PUBLISHED_RATES = {
    "libero_spatial": 98.6,
    "libero_object": 99.2,
    "libero_goal": 97.4,
    "libero_10": 93.2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_FILE)
    parser.add_argument("--runtime-config", type=Path, default=RUNTIME_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suites", default=DEFAULT_SUITES)
    parser.add_argument("--task-ids", default=None, help="Comma-separated task IDs; default: 0..9")
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--n-action-steps", type=int, default=4)
    parser.add_argument("--observation-size", type=int, default=128)
    parser.add_argument("--record-first-task-per-suite", action="store_true")
    parser.add_argument("--show-progress", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def parse_ints(value: str | None) -> list[int] | None:
    if value is None:
        return None
    values = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not values:
        raise ValueError("--task-ids must contain at least one integer")
    return values


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def durable_append(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_number}") from exc
    return records


def record_key(record: dict[str, Any]) -> tuple[str, int, int]:
    return record["suite"], int(record["task_id"]), int(record["init_state_index"])


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return [100 * (centre - margin), 100 * (centre + margin)]


def make_summary(
    records: list[dict[str, Any]],
    suites: list[str],
    task_ids: list[int] | None,
    episodes_per_task: int,
    start_seed: int,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["suite"] in suites:
            grouped[record["suite"]].append(record)

    per_suite = {}
    for suite in suites:
        suite_records = grouped[suite]
        successes = sum(bool(record["success"]) for record in suite_records)
        count = len(suite_records)
        rate = 100 * successes / count if count else None
        target = PUBLISHED_RATES.get(suite)
        per_suite[suite] = {
            "episodes_complete": count,
            "successes": successes,
            "success_rate_percent": rate,
            "wilson_95_percent": wilson(successes, count),
            "published_mint30m_percent": target,
            "difference_percentage_points": rate - target if rate is not None and target is not None else None,
            "mean_episode_seconds": (
                float(np.mean([record["eval_seconds"] for record in suite_records]))
                if suite_records
                else None
            ),
        }

    selected = [record for record in records if record["suite"] in suites]
    successes = sum(bool(record["success"]) for record in selected)
    count = len(selected)
    task_count = len(task_ids) if task_ids is not None else 10
    expected = len(suites) * task_count * episodes_per_task
    return {
        "protocol": {
            "suites": suites,
            "task_ids": task_ids if task_ids is not None else list(range(10)),
            "episodes_per_task": episodes_per_task,
            "expected_episodes": expected,
            "explicit_fixed_init_states": True,
            "start_seed": start_seed,
        },
        "progress": {
            "episodes_complete": count,
            "episodes_expected": expected,
            "fraction_complete": count / expected if expected else 1.0,
        },
        "per_suite": per_suite,
        "overall": {
            "episodes_complete": count,
            "successes": successes,
            "success_rate_percent": 100 * successes / count if count else None,
            "wilson_95_percent": wilson(successes, count),
            "published_mint30m_percent": 97.1,
        },
    }


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    args = parse_args()
    if not 1 <= args.episodes_per_task <= 50:
        raise ValueError("--episodes-per-task must be in [1, 50]")

    args.policy = args.policy.expanduser().resolve()
    args.tokenizer = args.tokenizer.expanduser().resolve()
    args.runtime_config = args.runtime_config.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    suites = [item.strip() for item in args.suites.split(",") if item.strip()]
    task_ids_filter = parse_ints(args.task_ids)
    if not suites:
        raise ValueError("--suites must contain at least one suite")
    if not (args.policy / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing policy weights under {args.policy}")
    if not args.tokenizer.is_file():
        raise FileNotFoundError(f"Missing tokenizer checkpoint: {args.tokenizer}")
    if not (args.runtime_config / "config.json").is_file():
        raise FileNotFoundError(f"Missing runtime config under {args.runtime_config}")
    if not (SIGLIP_SNAPSHOT / "tokenizer.json").is_file():
        raise FileNotFoundError(f"Missing SigLIP tokenizer snapshot: {SIGLIP_SNAPSHOT}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = args.output_dir / "episodes.jsonl"
    summary_path = args.output_dir / "summary.json"
    metadata_path = args.output_dir / "run_metadata.json"
    if args.no_resume and episodes_path.exists():
        raise FileExistsError(f"Refusing existing result file: {episodes_path}")
    records = load_records(episodes_path)
    completed = {record_key(record) for record in records}

    init_logging()
    if not args.show_progress:
        lerobot_eval_module.inside_slurm = lambda: True
    set_seed(args.start_seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    metadata: dict[str, Any] = {
        "created_unix_time": time.time(),
        "source_revision": git_revision(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "lerobot": package_version("lerobot"),
        "lerobot_policy_mint_light": package_version("lerobot_policy_mint_light"),
        "mujoco": package_version("mujoco"),
        "robosuite": package_version("robosuite"),
        "hf_libero": package_version("hf-libero"),
        "policy": str(args.policy),
        "tokenizer": str(args.tokenizer),
        "runtime_config": str(args.runtime_config),
        "siglip_metadata": str(SIGLIP_SNAPSHOT),
        "suites": suites,
        "task_ids": task_ids_filter,
        "episodes_per_task": args.episodes_per_task,
        "start_seed": args.start_seed,
        "n_action_steps": args.n_action_steps,
        "observation_size": args.observation_size,
        "resumed_records": len(records),
    }
    atomic_json(metadata_path, metadata)

    # Avoid any Hub lookup while still constructing the bundled SigLIP text tower.
    LanguageEncoder.MODEL_NAME = str(SIGLIP_SNAPSHOT)
    print(f"Loading MINT-Light policy from {args.policy}", flush=True)
    load_started = time.time()
    policy_cfg = PreTrainedConfig.from_pretrained(
        args.runtime_config,
        cli_overrides=[
            f"--vqvae_name_or_path={args.tokenizer}",
            f"--n_action_steps={args.n_action_steps}",
            "--device=cuda",
        ],
    )
    policy_cfg.pretrained_path = args.policy
    env_cfg = LiberoEnvConfig(
        task=",".join(suites),
        task_ids=task_ids_filter,
        observation_height=args.observation_size,
        observation_width=args.observation_size,
    )
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(args.policy),
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "rename_observations_processor": {"rename_map": {}},
            "mint_light_tokenizer_processor": {"tokenizer_name": str(SIGLIP_SNAPSHOT)},
        },
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg, policy_cfg=policy_cfg
    )
    metadata.update(
        {
            "model_load_seconds": time.time() - load_started,
            "parameter_count": sum(parameter.numel() for parameter in policy.parameters()),
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in policy.parameters() if parameter.requires_grad
            ),
            "cuda_allocated_after_load_bytes": torch.cuda.memory_allocated(),
        }
    )
    atomic_json(metadata_path, metadata)
    print(
        f"Policy ready in {metadata['model_load_seconds']:.1f}s; "
        f"CUDA allocated={metadata['cuda_allocated_after_load_bytes'] / 2**30:.2f} GiB; "
        f"resuming={len(records)}",
        flush=True,
    )

    for suite_name in suites:
        task_suite = _get_suite(suite_name)
        available_task_ids = list(range(task_suite.n_tasks))
        selected_task_ids = task_ids_filter if task_ids_filter is not None else available_task_ids
        invalid = sorted(set(selected_task_ids) - set(available_task_ids))
        if invalid:
            raise ValueError(f"Invalid task IDs for {suite_name}: {invalid}")

        for task_id in selected_task_ids:
            task = task_suite.get_task(task_id)
            available_states = len(get_task_init_states(task_suite, task_id))
            if args.episodes_per_task > available_states:
                raise ValueError(
                    f"{suite_name} task {task_id} only has {available_states} init states"
                )
            pending = [
                index
                for index in range(args.episodes_per_task)
                if (suite_name, task_id, index) not in completed
            ]
            if not pending:
                continue

            first_pending = pending[0]

            def make_one_env() -> LiberoEnv:
                return LiberoEnv(
                    task_suite=task_suite,
                    task_id=task_id,
                    task_suite_name=suite_name,
                    obs_type=env_cfg.obs_type,
                    render_mode=env_cfg.render_mode,
                    observation_width=args.observation_size,
                    observation_height=args.observation_size,
                    init_states=True,
                    episode_index=first_pending,
                    n_envs=1,
                    control_mode=env_cfg.control_mode,
                )

            vector_env: gym.vector.SyncVectorEnv | None = None
            try:
                vector_env = gym.vector.SyncVectorEnv(
                    [make_one_env], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
                )
                for init_state_index in pending:
                    # LeRobot's LiberoEnv advances this during resets. Overwrite it before
                    # every measured episode so success-dependent autoresets cannot skip states.
                    vector_env.envs[0].init_state_id = init_state_index
                    seed = args.start_seed + init_state_index
                    should_record = (
                        args.record_first_task_per_suite
                        and task_id == 0
                        and init_state_index == 0
                    )
                    video_dir = args.output_dir / "videos" / suite_name / f"task_{task_id:02d}"
                    print(
                        f"RUN {suite_name} task={task_id} init={init_state_index} "
                        f"seed={seed} instruction={task.language!r}",
                        flush=True,
                    )
                    started = time.time()
                    with torch.inference_mode():
                        result = lerobot_eval_module.eval_policy(
                            env=vector_env,
                            policy=policy,
                            env_preprocessor=env_preprocessor,
                            env_postprocessor=env_postprocessor,
                            preprocessor=preprocessor,
                            postprocessor=postprocessor,
                            n_episodes=1,
                            max_episodes_rendered=1 if should_record else 0,
                            videos_dir=video_dir if should_record else None,
                            start_seed=seed,
                        )

                    episode = result["per_episode"][0]
                    record = {
                        "suite": suite_name,
                        "task_id": task_id,
                        "task_name": task.name,
                        "instruction": task.language,
                        "init_state_index": init_state_index,
                        "seed": seed,
                        "success": bool(episode["success"]),
                        "sum_reward": float(episode["sum_reward"]),
                        "max_reward": float(episode["max_reward"]),
                        "eval_seconds": time.time() - started,
                        "video_paths": result.get("video_paths", []),
                    }
                    durable_append(episodes_path, record)
                    records.append(record)
                    completed.add(record_key(record))
                    summary = make_summary(
                        records,
                        suites,
                        task_ids_filter,
                        args.episodes_per_task,
                        args.start_seed,
                    )
                    atomic_json(summary_path, summary)
                    print(
                        f"DONE success={record['success']} reward={record['sum_reward']:.3f} "
                        f"seconds={record['eval_seconds']:.1f} "
                        f"progress={summary['progress']['episodes_complete']}/"
                        f"{summary['progress']['episodes_expected']}",
                        flush=True,
                    )
            finally:
                if vector_env is not None:
                    vector_env.close()
                gc.collect()
                torch.cuda.empty_cache()

    summary = make_summary(
        records,
        suites,
        task_ids_filter,
        args.episodes_per_task,
        args.start_seed,
    )
    atomic_json(summary_path, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
