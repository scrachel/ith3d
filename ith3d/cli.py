"""Command-line interface for ith3d."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ith3d",
        description="Quantify 3D intra-tumour heterogeneity (ITH) from CT volumes.",
    )
    parser.add_argument("--image", required=True, help="CT volume (.nii/.nii.gz) or DICOM dir.")
    parser.add_argument("--seg", required=True, help="Tumour mask (.nii/.nii.gz/.dcm).")
    parser.add_argument("-k", "--cluster", type=int, default=None, help="Number of sub-regions.")
    parser.add_argument("--auto-k", action="store_true", help="Select K by silhouette score.")
    parser.add_argument("--radius", type=int, default=2, help="Neighbourhood half-width (default 2 -> 5x5x5).")
    parser.add_argument("--workers", type=int, default=None, help="Worker processes.")
    parser.add_argument("--serial", action="store_true", help="Disable multiprocessing.")
    parser.add_argument("--no-fast", action="store_true", help="Disable K-Means subsampling.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--out-roi", default=None, help="Write the cluster label map here (NIfTI).")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of plain text.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.cluster is None and not args.auto_k:
        parser.error("Provide -k/--cluster, or --auto-k.")

    from .io import load_image, load_seg, save_label_map, validate_shapes
    from .pipeline import compute_ith3d
    from .roi import reconstruct_label_map

    try:
        result = compute_ith3d(
            args.image,
            args.seg,
            cluster=args.cluster,
            radius=args.radius,
            parallel=not args.serial,
            workers=args.workers,
            fast=not args.no_fast,
            random_state=args.seed,
            auto_cluster=args.auto_k,
            keep_label_map=True,
        )
    except Exception as exc:
        logging.error("Failed: %s", exc)
        return 1

    if args.out_roi:
        image = load_image(args.image)
        seg = load_seg(args.seg)
        validate_shapes(image, seg)
        full = reconstruct_label_map(seg, result.label_map, result.target_point)
        save_label_map(full, args.seg, args.out_roi)
        logging.info("Wrote label map to %s", args.out_roi)

    if args.json:
        import json

        print(
            json.dumps(
                {
                    "ith_score": result.ith_score,
                    "n_clusters": result.n_clusters,
                    "n_voxels": result.n_voxels,
                },
                indent=2,
            )
        )
    else:
        print(f"ITH score   : {result.ith_score:.6f}")
        print(f"Clusters    : {result.n_clusters}")
        print(f"Tumour voxels: {result.n_voxels}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
