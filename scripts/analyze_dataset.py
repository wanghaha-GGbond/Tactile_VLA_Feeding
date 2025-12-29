#!/usr/bin/env python
"""Analyze HDF5 dataset quality.

Usage:
    python scripts/analyze_dataset.py data/sim_tactile_data/feeding_test.hdf5
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def analyze_dataset(path: str, show_plots: bool = True):
    """Analyze dataset quality and print statistics."""

    def _fmt_attr(v):
        if v is None:
            return None
        if isinstance(v, bytes):
            return v.decode("utf-8", errors="replace").strip()
        if isinstance(v, str):
            return v.strip()
        if isinstance(v, np.ndarray) and v.shape == ():
            return _fmt_attr(v.item())
        return v
    
    print("=" * 60)
    print(f"Dataset Analysis: {Path(path).name}")
    print("=" * 60)
    
    with h5py.File(path, "r") as f:
        # Metadata
        print("\n📋 Metadata:")
        for key, val in f.attrs.items():
            print(f"   {key}: {val}")
        
        # Find episodes - handle both formats: "episode_X" and "episodes/XXXXXX"
        if "episodes" in f:
            ep_group = f["episodes"]
            episodes = sorted(ep_group.keys())
            get_ep = lambda ep: ep_group[ep]
        else:
            episodes = sorted([k for k in f.keys() if k.startswith("episode_")])
            get_ep = lambda ep: f[ep]
        print(f"\n📁 Episodes: {len(episodes)}")
        
        all_timestamps = []
        all_images = []
        all_tactile = []
        all_torques = []
        all_labels = []
        ep_lengths = []
        per_ep_stats = []
        
        for ep in episodes:
            grp = get_ep(ep)
            ts = grp["timestamp"][:]
            img = grp["image"][:]
            tac = grp["tactile_force"][:]
            tor = grp["joint_torque"][:]
            lab = grp["label"][:]

            force_mag = np.linalg.norm(tac, axis=1)
            contact_steps_001 = int((force_mag > 0.01).sum())
            contact_steps_01 = int((force_mag > 0.1).sum())
            slip_steps = int((lab == 1).sum())
            slip_steps_in_contact = int(((lab == 1) & (force_mag > 0.01)).sum())

            ep_attrs = dict(grp.attrs.items())
            per_ep_stats.append(
                {
                    "episode": ep,
                    "steps": int(len(ts)),
                    "force_max": float(force_mag.max()) if len(force_mag) else 0.0,
                    "contact_steps_001": contact_steps_001,
                    "contact_steps_01": contact_steps_01,
                    "slip_steps": slip_steps,
                    "slip_steps_in_contact": slip_steps_in_contact,
                    "attrs": ep_attrs,
                }
            )
            
            all_timestamps.append(ts)
            all_images.append(img)
            all_tactile.append(tac)
            all_torques.append(tor)
            all_labels.append(lab)
            ep_lengths.append(len(ts))
        
        # Concatenate
        timestamps = np.concatenate(all_timestamps)
        images = np.concatenate(all_images)
        tactile = np.concatenate(all_tactile)
        torques = np.concatenate(all_torques)
        labels = np.concatenate(all_labels)
        
        total_steps = len(timestamps)
        
        print(f"\n📊 Episode Statistics:")
        print(f"   Total steps: {total_steps}")
        print(f"   Steps per episode: {np.mean(ep_lengths):.1f} ± {np.std(ep_lengths):.1f}")
        print(f"   Min/Max: {min(ep_lengths)} / {max(ep_lengths)}")

        print(f"\n🧾 Per-episode contact/slip (thresholds: |F|>0.01 and |F|>0.1):")
        for s in per_ep_stats:
            contact_ratio_001 = (s["contact_steps_001"] / s["steps"]) if s["steps"] else 0.0
            contact_ratio_01 = (s["contact_steps_01"] / s["steps"]) if s["steps"] else 0.0
            slip_ratio_all = (s["slip_steps"] / s["steps"]) if s["steps"] else 0.0
            slip_ratio_in_contact = (
                (s["slip_steps_in_contact"] / s["contact_steps_001"]) if s["contact_steps_001"] else 0.0
            )

            attrs = s["attrs"]
            attr_contact_steps = _fmt_attr(attrs.get("contact_steps", None))
            food_type = _fmt_attr(attrs.get("food_type", None))
            slip_v = _fmt_attr(attrs.get("slip_v_thresh", None))
            slip_f = _fmt_attr(attrs.get("slip_f_thresh", None))
            slip_aug = _fmt_attr(attrs.get("slip_augment", None))
            arm_motion = _fmt_attr(attrs.get("arm_motion", None))

            extra = []
            if food_type is not None:
                extra.append(f"food={food_type}")
            if attr_contact_steps is not None:
                extra.append(f"attr_contact_steps={int(attr_contact_steps)}")
            if slip_v is not None:
                extra.append(f"v_th={float(slip_v):g}")
            if slip_f is not None:
                extra.append(f"f_th={float(slip_f):g}")
            if slip_aug is not None:
                extra.append(f"augment={int(slip_aug)}")
            if arm_motion is not None:
                extra.append(f"arm_motion={int(arm_motion)}")
            extra_str = (" | " + ", ".join(extra)) if extra else ""

            print(
                f"   {s['episode']}: steps={s['steps']}, Fmax={s['force_max']:.3f}, "
                f"contact@0.01={s['contact_steps_001']} ({contact_ratio_001*100:.1f}%), "
                f"contact@0.1={s['contact_steps_01']} ({contact_ratio_01*100:.1f}%), "
                f"slip={s['slip_steps']} ({slip_ratio_all*100:.1f}%), "
                f"slip_in_contact@0.01={slip_ratio_in_contact*100:.1f}%"
                f"{extra_str}"
            )
        
        # Timestamp analysis
        print(f"\n⏱️  Timestamps:")
        dts = np.diff(timestamps)
        dts = dts[dts > 0]  # Ignore episode boundaries
        if len(dts) > 0:
            print(f"   dt mean: {np.mean(dts)*1000:.2f} ms")
            print(f"   dt std:  {np.std(dts)*1000:.2f} ms")
        print(f"   Total duration: {timestamps.max():.2f} s")
        
        # Image analysis
        print(f"\n🖼️  Images ({images.shape}):")
        print(f"   dtype: {images.dtype}")
        print(f"   Range: [{images.min()}, {images.max()}]")
        print(f"   Mean brightness: {images.mean():.1f}")
        # Check if images are all black
        black_ratio = np.mean(images.mean(axis=(1,2,3)) < 5)
        if black_ratio > 0.1:
            print(f"   ⚠️  Warning: {black_ratio*100:.1f}% frames are nearly black")
        else:
            print(f"   ✓ Images look valid")
        
        # Tactile analysis
        print(f"\n🖐️  Tactile Forces ({tactile.shape}):")
        print(f"   dtype: {tactile.dtype}")
        for i, name in enumerate(["Lx", "Ly", "Lz", "Rx", "Ry", "Rz"]):
            col = tactile[:, i]
            print(f"   {name}: mean={col.mean():+.4f}, std={col.std():.4f}, range=[{col.min():.4f}, {col.max():.4f}]")
        
        # Check for contact events
        force_mag = np.linalg.norm(tactile, axis=1)
        contact_ratio_001 = np.mean(force_mag > 0.01)
        contact_ratio_01 = np.mean(force_mag > 0.1)
        print(f"   Contact ratio (|F|>0.01): {contact_ratio_001*100:.1f}%")
        print(f"   Contact ratio (|F|>0.1):  {contact_ratio_01*100:.1f}%")
        
        # Joint torque analysis
        print(f"\n🔧 Joint Torques ({torques.shape}):")
        print(f"   dtype: {torques.dtype}")
        for i in range(7):
            col = torques[:, i]
            print(f"   J{i+1}: mean={col.mean():+.3f}, std={col.std():.3f}, range=[{col.min():.3f}, {col.max():.3f}]")
        
        # Label analysis
        print(f"\n🏷️  Slip Labels:")
        unique, counts = np.unique(labels, return_counts=True)
        label_names = {0: "no_slip", 1: "slip"}
        for u, c in zip(unique, counts):
            name = label_names.get(u, f"unknown({u})")
            print(f"   {name}: {c} ({c/len(labels)*100:.1f}%)")
        
        # Data quality summary
        print("\n" + "=" * 60)
        print("📈 Quality Summary:")
        
        issues = []
        if black_ratio > 0.5:
            issues.append("Many black images (camera may not be rendering)")
        if contact_ratio_001 < 0.01:
            issues.append("Very few contact events detected")
        if np.std(torques) < 0.001:
            issues.append("Joint torques have no variance")
        if len(unique) == 1:
            issues.append("Only one label class present")
        else:
            # Heuristic: warn if slip is extremely imbalanced.
            slip_ratio = float(np.mean(labels == 1)) if len(labels) else 0.0
            if slip_ratio < 0.01:
                issues.append("Very few slip=1 labels (hard to train slip predictor)")
            if slip_ratio > 0.99:
                issues.append("Almost all labels are slip=1 (threshold may be too low)")
        
        if issues:
            print("   ⚠️  Potential Issues:")
            for issue in issues:
                print(f"      - {issue}")
        else:
            print("   ✓ Dataset looks good!")
        
        print("=" * 60)
        
        # Plotting
        if show_plots:
            try:
                import matplotlib.pyplot as plt
                
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                
                # Sample images
                ax = axes[0, 0]
                sample_indices = np.linspace(0, len(images)-1, 9, dtype=int)
                grid = np.concatenate([
                    np.concatenate([images[i] for i in sample_indices[:3]], axis=1),
                    np.concatenate([images[i] for i in sample_indices[3:6]], axis=1),
                    np.concatenate([images[i] for i in sample_indices[6:]], axis=1),
                ], axis=0)
                ax.imshow(grid)
                ax.set_title("Sample Images (start → end)")
                ax.axis("off")
                
                # Tactile forces over time
                ax = axes[0, 1]
                ax.plot(force_mag, alpha=0.7)
                ax.set_xlabel("Step")
                ax.set_ylabel("Force Magnitude")
                ax.set_title("Tactile Force Magnitude")
                ax.grid(True, alpha=0.3)
                
                # Joint torques
                ax = axes[0, 2]
                for i in range(7):
                    ax.plot(torques[:, i], label=f"J{i+1}", alpha=0.7)
                ax.set_xlabel("Step")
                ax.set_ylabel("Torque")
                ax.set_title("Joint Torques")
                ax.legend(loc="upper right", fontsize=8)
                ax.grid(True, alpha=0.3)
                
                # Label distribution
                ax = axes[1, 0]
                ax.bar([label_names.get(u, str(u)) for u in unique], counts, color=["green", "red"][:len(unique)])
                ax.set_ylabel("Count")
                ax.set_title("Slip Label Distribution")
                
                # Tactile force distribution
                ax = axes[1, 1]
                ax.hist(force_mag, bins=50, edgecolor="black", alpha=0.7)
                ax.set_xlabel("Force Magnitude")
                ax.set_ylabel("Count")
                ax.set_title("Force Magnitude Distribution")
                ax.axvline(0.1, color="red", linestyle="--", label="Contact threshold")
                ax.legend()
                
                # Episode lengths
                ax = axes[1, 2]
                ax.bar(range(len(ep_lengths)), ep_lengths, color="steelblue")
                ax.set_xlabel("Episode")
                ax.set_ylabel("Steps")
                ax.set_title("Episode Lengths")
                ax.axhline(np.mean(ep_lengths), color="red", linestyle="--", label=f"Mean: {np.mean(ep_lengths):.0f}")
                ax.legend()
                
                plt.tight_layout()
                
                # Save figure
                fig_path = Path(path).with_suffix(".analysis.png")
                plt.savefig(fig_path, dpi=150)
                print(f"\n📊 Plot saved to: {fig_path}")
                
                plt.show()
                
            except ImportError:
                print("\n(Install matplotlib for visualization: pip install matplotlib)")


def main():
    parser = argparse.ArgumentParser(description="Analyze HDF5 dataset quality")
    parser.add_argument("path", type=str, help="Path to HDF5 file")
    parser.add_argument("--no-plots", action="store_true", help="Skip plotting")
    args = parser.parse_args()
    
    analyze_dataset(args.path, show_plots=not args.no_plots)


if __name__ == "__main__":
    main()
