#!/usr/bin/env python
"""Unit tests for HDF5 writer, reader, and slip labeler."""

from __future__ import annotations

import os
import tempfile
import unittest

import h5py
import numpy as np

from src.datasets.hdf5_writer import EpisodeHdf5Writer, Hdf5WriterConfig
from src.datasets.hdf5_reader import Hdf5Reader, Episode
from src.datasets.schema import DEFAULT_SCHEMA
from src.labels.slip import SlipLabeler, SlipLabelerConfig


class TestHdf5Writer(unittest.TestCase):
    def test_write_and_read_episode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.hdf5")

            T = 10
            with EpisodeHdf5Writer(path=path, episode_id=0) as w:
                for t in range(T):
                    w.append_step(
                        timestamp=float(t) * 0.016,
                        image=np.zeros((224, 224, 3), dtype=np.uint8),
                        tactile_force=np.zeros(6, dtype=np.float32),
                        joint_torque=np.zeros(7, dtype=np.float32),
                        label=0,
                    )

            # Verify shapes and dtypes
            with h5py.File(path, "r") as f:
                ep = f["episodes/000000"]
                self.assertEqual(ep["timestamp"].shape, (T,))
                self.assertEqual(ep["timestamp"].dtype, np.float64)

                self.assertEqual(ep["image"].shape, (T, 224, 224, 3))
                self.assertEqual(ep["image"].dtype, np.uint8)

                self.assertEqual(ep["tactile_force"].shape, (T, 6))
                self.assertEqual(ep["tactile_force"].dtype, np.float32)

                self.assertEqual(ep["joint_torque"].shape, (T, 7))
                self.assertEqual(ep["joint_torque"].dtype, np.float32)

                self.assertEqual(ep["label"].shape, (T,))
                self.assertEqual(ep["label"].dtype, np.int8)


class TestHdf5Reader(unittest.TestCase):
    def test_read_episode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.hdf5")

            T = 20
            # Write two episodes
            for ep_id in range(2):
                with EpisodeHdf5Writer(path=path, episode_id=ep_id) as w:
                    for t in range(T):
                        w.append_step(
                            timestamp=float(t) * 0.016,
                            image=np.full((224, 224, 3), ep_id, dtype=np.uint8),
                            tactile_force=np.full(6, t, dtype=np.float32),
                            joint_torque=np.full(7, t, dtype=np.float32),
                            label=t % 2,
                        )

            # Read back
            reader = Hdf5Reader(path)
            self.assertEqual(reader.num_episodes, 2)
            self.assertEqual(reader.episode_ids, [0, 1])

            ep = reader.load_episode(0)
            self.assertIsInstance(ep, Episode)
            self.assertEqual(len(ep), T)
            self.assertEqual(ep.image.shape, (T, 224, 224, 3))
            self.assertTrue(np.all(ep.image == 0))  # First episode filled with 0

            ep1 = reader.load_episode(1)
            self.assertTrue(np.all(ep1.image == 1))  # Second episode filled with 1

    def test_iteration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.hdf5")

            # Write 3 episodes
            for ep_id in range(3):
                with EpisodeHdf5Writer(path=path, episode_id=ep_id) as w:
                    for t in range(5):
                        w.append_step(
                            timestamp=float(t) * 0.016,
                            image=np.zeros((224, 224, 3), dtype=np.uint8),
                            tactile_force=np.zeros(6, dtype=np.float32),
                            joint_torque=np.zeros(7, dtype=np.float32),
                            label=0,
                        )

            reader = Hdf5Reader(path)
            episodes = list(reader)
            self.assertEqual(len(episodes), 3)

    def test_get_window(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.hdf5")

            T = 50
            with EpisodeHdf5Writer(path=path, episode_id=0) as w:
                for t in range(T):
                    w.append_step(
                        timestamp=float(t),
                        image=np.full((224, 224, 3), t % 256, dtype=np.uint8),
                        tactile_force=np.full(6, t, dtype=np.float32),
                        joint_torque=np.full(7, t, dtype=np.float32),
                        label=t % 2,
                    )

            reader = Hdf5Reader(path)
            ep = reader.load_episode(0)

            ts, img, tac, tor, lab = ep.get_window(10, 20)
            self.assertEqual(ts.shape, (10,))
            self.assertEqual(img.shape, (10, 224, 224, 3))
            self.assertEqual(tac.shape, (10, 6))
            self.assertEqual(tor.shape, (10, 7))
            self.assertEqual(lab.shape, (10,))

            # Check values
            np.testing.assert_array_equal(ts, np.arange(10, 20, dtype=np.float64))


class TestSlipLabeler(unittest.TestCase):
    def test_no_slip_when_stationary(self):
        labeler = SlipLabeler()
        label = labeler.compute(
            object_velocity=np.zeros(3),
            palm_velocity=np.zeros(3),
            contact_normal=np.array([0, 0, 1]),
            normal_force=5.0,
        )
        self.assertEqual(label, 0)

    def test_slip_detected(self):
        labeler = SlipLabeler(SlipLabelerConfig(v_tangent_thresh=0.01))
        # Object sliding tangentially at 0.05 m/s
        label = labeler.compute(
            object_velocity=np.array([0.05, 0.0, 0.0]),
            palm_velocity=np.zeros(3),
            contact_normal=np.array([0, 0, 1]),
            normal_force=5.0,
        )
        self.assertEqual(label, 1)

    def test_no_slip_below_force_threshold(self):
        labeler = SlipLabeler(
            SlipLabelerConfig(v_tangent_thresh=0.01, normal_force_thresh=1.0)
        )
        label = labeler.compute(
            object_velocity=np.array([0.05, 0.0, 0.0]),
            palm_velocity=np.zeros(3),
            contact_normal=np.array([0, 0, 1]),
            normal_force=0.2,  # below threshold → no contact
        )
        self.assertEqual(label, 0)


if __name__ == "__main__":
    unittest.main()
