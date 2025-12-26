#!/usr/bin/env python
"""Command-line interface for collecting feeding-task datasets.

Usage examples:
    # Collect using mock adapter (for testing)
    python -m src.collect.collect_dataset --mock --episodes 5 --max-steps 100 --output data/sim_tactile_data/mock_test.hdf5

    # Collect using Isaac Lab (you need to implement/register your adapter)
    python -m src.collect.collect_dataset --adapter your_module.YourAdapter --episodes 10 --output data/sim_tactile_data/run_01.hdf5
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Optional, Type

import numpy as np

# Ensure project root on path for relative imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.collect.isaaclab.adapter_base import IsaacLabAdapterBase, StepData
from src.collect.mock_adapter import MockAdapter
from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig


def load_adapter_class(dotted_path: str) -> Type[IsaacLabAdapterBase]:
    """Dynamically import an adapter class from a dotted module path."""
    module_path, class_name = dotted_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    if not issubclass(cls, IsaacLabAdapterBase):
        raise TypeError(f"{dotted_path} is not a subclass of IsaacLabAdapterBase")
    return cls


def collect_episode(
    adapter: IsaacLabAdapterBase,
    writer: EpisodeHdf5Writer,
    slip_labeler: SlipLabeler,
    max_steps: int,
    action_dim: int = 7,
) -> int:
    """Collect one episode, returns number of steps recorded."""
    obs = adapter.reset()
    steps = 0

    while steps < max_steps:
        label = slip_labeler.compute(
            object_velocity=obs.object_velocity,
            palm_velocity=obs.palm_velocity,
            contact_normal=obs.contact_normal,
            normal_force=obs.normal_force,
        )

        writer.append_step(
            timestamp=obs.timestamp,
            image=obs.image,
            tactile_force=obs.tactile_force,
            joint_torque=obs.joint_torque,
            label=label,
        )

        steps += 1

        if obs.done:
            break

        # Generate dummy action (zeros) for mock; real policy would produce action
        action = np.zeros(action_dim, dtype=np.float32)
        obs = adapter.step(action)

    return steps


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Collect feeding-task dataset")
    parser.add_argument("--mock", action="store_true", help="Use mock adapter for testing")
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Dotted path to adapter class (e.g. mymodule.MyAdapter)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to collect",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Max steps per episode",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Output HDF5 file path",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=1.0 / 60.0,
        help="Timestep in seconds (mock adapter only)",
    )
    parser.add_argument(
        "--slip-v-thresh",
        type=float,
        default=0.01,
        help="Tangential velocity threshold for slip detection (m/s)",
    )
    parser.add_argument(
        "--slip-f-thresh",
        type=float,
        default=0.5,
        help="Normal force threshold for contact gating (N)",
    )

    args = parser.parse_args(argv)

    if args.mock:
        print("[INFO] Using MockAdapter for testing")
        adapter: IsaacLabAdapterBase = MockAdapter(
            dt=args.dt,
            max_steps=args.max_steps,
            seed=args.seed,
        )
    elif args.adapter:
        print(f"[INFO] Loading adapter: {args.adapter}")
        AdapterCls = load_adapter_class(args.adapter)
        adapter = AdapterCls()  # assume default constructor; customize as needed
    else:
        parser.error("Must specify --mock or --adapter")

    slip_cfg = SlipLabelerConfig(
        v_tangent_thresh=args.slip_v_thresh,
        normal_force_thresh=args.slip_f_thresh,
        use_contact_gating=True,
    )
    slip_labeler = SlipLabeler(slip_cfg)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "dt": adapter.dt,
        "max_steps": args.max_steps,
        "slip_config": {
            "v_tangent_thresh": slip_cfg.v_tangent_thresh,
            "normal_force_thresh": slip_cfg.normal_force_thresh,
        },
        "collected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    total_steps = 0
    for ep_id in range(args.episodes):
        print(f"[INFO] Collecting episode {ep_id + 1}/{args.episodes}...", end=" ", flush=True)
        with EpisodeHdf5Writer(
            path=str(output_path),
            episode_id=ep_id,
            schema=DEFAULT_SCHEMA,
            config=Hdf5WriterConfig(),
            meta=meta if ep_id == 0 else None,
        ) as writer:
            steps = collect_episode(
                adapter=adapter,
                writer=writer,
                slip_labeler=slip_labeler,
                max_steps=args.max_steps,
            )
            total_steps += steps
        print(f"done ({steps} steps)")

    adapter.close()
    print(f"[DONE] Saved {args.episodes} episodes ({total_steps} total steps) to {output_path}")


if __name__ == "__main__":
    main()
