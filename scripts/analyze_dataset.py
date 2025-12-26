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
        
        for ep in episodes:
            grp = get_ep(ep)
            ts = grp["timestamp"][:]
            img = grp["image"][:]
            tac = grp["tactile_force"][:]
            tor = grp["joint_torque"][:]
            lab = grp["label"][:]
            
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
        contact_ratio = np.mean(force_mag > 0.1)
        print(f"   Contact ratio (|F|>0.1): {contact_ratio*100:.1f}%")
        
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
        if contact_ratio < 0.01:
            issues.append("Very few contact events detected")
        if np.std(torques) < 0.001:
            issues.append("Joint torques have no variance")
        if len(unique) == 1:
            issues.append("Only one label class present")
        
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
