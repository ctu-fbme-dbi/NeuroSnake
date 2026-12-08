#!/usr/bin/env python3
"""
render_tracts.py — Generate track density (TDI) figures

This script converts MRtrix .tck tractograms into track density images
and renders them using Nilearn's plot_glass_brain or plot_stat_map
to create high-quality, publication-ready pictures.
"""

import os
import glob
import subprocess
import argparse
from pathlib import Path

import nilearn.plotting as plotting

def main():
    parser = argparse.ArgumentParser(description="Render tractograms for publication")
    parser.add_argument("--subject-dir", required=True, help="Path to subject directory (e.g., /data/study/output/sub-01)")
    parser.add_argument("--out-dir", default="results/figures", help="Output directory for figures")
    parser.add_argument("--hemisphere", choices=["left", "right", "both"], default="both")
    parser.add_argument("--engine", default="mrtrix_tract_st", help="Tractography engine directory")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    subject_dir = Path(args.subject_dir)
    tract_dir = subject_dir / args.engine
    underlay_path = subject_dir / "masks" / "mean_b0.nii.gz"

    if not underlay_path.exists():
        print(f"Underlay not found at {underlay_path}")
        return

    # Find the target method folders (e.g., left_ants_competitive)
    search_pattern = "*" if args.hemisphere == "both" else f"{args.hemisphere}_*"
    method_dirs = glob.glob(str(tract_dir / search_pattern))
    method_dirs = [d for d in method_dirs if os.path.isdir(d) and not d.endswith("_results")]

    if not method_dirs:
        print(f"No tractography directories found in {tract_dir}")
        return

    for method_dir in method_dirs:
        method_name = os.path.basename(method_dir)
        print(f"\nProcessing {method_name}...")

        tck_files = glob.glob(os.path.join(method_dir, "*.tck"))
        if not tck_files:
            print("  No .tck files found. Skipping.")
            continue

        for tck_file in tck_files:
            tck_name = os.path.basename(tck_file).replace(".tck", "")
            density_file = os.path.join(method_dir, f"{tck_name}_density.nii.gz")

            if not os.path.exists(density_file):
                print(f"  Generating density map for {tck_name}...")
                subprocess.run([
                    "tckmap", tck_file, density_file,
                    "-template", str(underlay_path),
                    "-vox", "1.0", # upsample for nicer rendering
                    "-force", "-quiet"
                ], check=True)

            fig_glass_path = out_dir / f"{subject_dir.name}_{method_name}_{tck_name}_glass.png"
            fig_stat_path = out_dir / f"{subject_dir.name}_{method_name}_{tck_name}_ortho.png"

            print(f"  Rendering plots for {tck_name}...")

            try:
                # Glass brain projection
                display = plotting.plot_glass_brain(
                    density_file,
                    title=f"{method_name}: {tck_name}",
                    display_mode="lyrz",
                    cmap="hot",
                    colorbar=False,
                    annotate=False
                )
                display.savefig(fig_glass_path, dpi=300)
                display.close()

                display = plotting.plot_stat_map(
                    density_file,
                    bg_img=str(underlay_path),
                    title=f"{method_name}: {tck_name}",
                    display_mode="ortho",
                    cmap="hot",
                    cut_coords=(0, 0, 0), # Let nilearn guess the best cut
                    annotate=False,
                    colorbar=True
                )
                display.savefig(fig_stat_path, dpi=300)
                display.close()

            except Exception as e:
                print(f"  Error rendering {tck_name}: {e}")

    print(f"\nAll figures saved to: {out_dir.absolute()}")

if __name__ == "__main__":
    main()
