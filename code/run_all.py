"""Single entry point: reproduces every number and figure of the project.

    python run_all.py                    # real data from ../data  -> ../results
    python run_all.py --data PATH        # explicit file or folder -> ../results
    python run_all.py --synthetic        # artificial data         -> ../results_synthetic

Useful options: --results-dir DIR, --skip-pca, --skip-extra, --n-jobs N.
Real-data and synthetic outputs go to different folders on purpose, so
synthetic numbers can never be mistaken for real results.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src import config
from src.data_loading import find_data_file, load_raw
from src.pipeline import run_pipeline
from src.utils import get_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the full repeat-purchase prediction pipeline.")
    p.add_argument("--data", type=Path, default=None,
                   help="Online Retail file (.xlsx or .csv) or a folder containing it "
                        "(default: ../data/online_retail.csv or ../data/Online Retail.xlsx)")
    p.add_argument("--synthetic", action="store_true",
                   help="generate and use a synthetic dataset with the same schema "
                        "(outputs go to ../results_synthetic)")
    p.add_argument("--results-dir", type=Path, default=None,
                   help="output folder (default: ../results, or ../results_synthetic with --synthetic)")
    p.add_argument("--skip-pca", action="store_true", help="skip the optional PCA experiment")
    p.add_argument("--skip-extra", action="store_true",
                   help="skip the supplementary analysis (results/extra_analysis, ~15 s)")
    p.add_argument("--n-jobs", type=int, default=-1,
                   help="CPU cores for the random forest (-1 = all, default)")
    p.add_argument("--synthetic-scale", type=float, default=1.0,
                   help="size of the synthetic data relative to the real data (default 1.0)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    log = get_logger()
    if args.synthetic and args.data is not None:
        log.error("Use either --data or --synthetic, not both.")
        return 2

    if args.synthetic:
        from make_synthetic import generate_dataset
        log.info("SYNTHETIC MODE: generating artificial data (scale %.2f)", args.synthetic_scale)
        raw = generate_dataset(seed=config.SEED, scale=args.synthetic_scale)
        source = f"synthetic (make_synthetic.py, seed {config.SEED}, scale {args.synthetic_scale})"
        results_dir = args.results_dir or config.RESULTS_SYNTHETIC_DIR
    else:
        try:
            path = find_data_file(args.data)
        except FileNotFoundError as err:
            log.error("%s", err)
            return 1
        log.info("Reading %s (the xlsx file can take 1-2 minutes; the csv is much faster)", path)
        raw = load_raw(path)
        # Record the path relative to the project folder, so run_info.json does
        # not contain machine-specific absolute paths.
        try:
            source = path.resolve().relative_to(config.PROJECT_ROOT).as_posix()
        except ValueError:
            source = path.name
        results_dir = args.results_dir or config.RESULTS_DIR

    run_pipeline(raw, results_dir, synthetic=args.synthetic, data_source=source,
                 skip_pca=args.skip_pca, skip_extra=args.skip_extra, n_jobs=args.n_jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
