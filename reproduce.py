#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys
from pathlib import Path


# Print style ---------------------------------------------------------------------------------------
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_HEADER = "\033[38;5;45m"
C_DIM = "\033[2m"
C_INFO = "\033[38;5;39m"
C_SUCCESS = "\033[38;5;42m"
C_ERROR = "\033[38;5;196m"
C_YELLOW = "\033[33m"


def header(msg):
    print(f"\n{C_HEADER}{C_BOLD}{msg}{C_RESET}")


def step(msg):
    print(f"{C_INFO}›{C_RESET}  {C_HEADER}{C_BOLD}{msg}{C_RESET}")


def info(msg):
    print(f"{C_INFO}ℹ{C_RESET} {msg}")


def ok(msg):
    print(f"{C_SUCCESS}✔{C_RESET}  {C_DIM}{msg}{C_RESET}")


def fail(msg):
    print(f"{C_ERROR}✖{C_RESET}  {msg}", file=sys.stderr)
    raise SystemExit(1)


def log_done(msg):
    print(f"\n{C_SUCCESS}{C_BOLD}✔  {msg}{C_RESET}\n")


# Helpers ---------------------------------------------------------------------------------------
def run(*cmd):
    print(C_DIM, end="", flush=True)
    subprocess.run(cmd, check=True)
    print(C_RESET, end="", flush=True)


def load_dotenv(path: Path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def restore(repo_root: Path, rscript: str):
    step("0. Restoring dependencies")
    info("Restoring Python dependencies")
    run("uv", "sync")
    ok("Python dependencies ready")

    if not (repo_root / "renv.lock").exists():
        fail("renv.lock missing (required for replication)")

    info("Restoring R dependencies")
    run(
        rscript,
        "-e",
        'if (!requireNamespace("renv", quietly=TRUE)) install.packages("renv", repos="https://cloud.r-project.org"); renv::restore(prompt=FALSE)',
    )
    ok("R dependencies ready")


def run_pipeline(rscript: str, skip_data_prep: bool = False):
    # Make sure that if skipping data prep, the required data files are present
    if skip_data_prep:
        required = [
            Path("data/processed/share.parquet"),
            Path("artifacts/share.parquet"),
        ]
        missing = [p for p in required if not p.exists()]
        if missing:
            fail(
                "Cannot use --skip-data-prep. Missing files:\n"
                + "\n".join(str(p) for p in missing)
                + "\n\nPlease run without --skip-data-prep at least once to generate these files."
            )

        ok("Found prebuilt data (share.parquet)")

    commands = [
        ("1. Prepare data", [("py", "scripts/1_data/1_build_share_data.py")]),
        ("2. Preliminary analysis", [("r", "scripts/1_data/2_preliminary_analysis.R")]),
        (
            "3. Effects analysis",
            [
                ("py", "scripts/2_effects_of_ssp_on_mortality/1_linear_effects.py"),
                ("py", "scripts/2_effects_of_ssp_on_mortality/2_non_linear_effects.py"),
                ("r", "scripts/2_effects_of_ssp_on_mortality/1_linear_effects_plots.R"),
                (
                    "r",
                    "scripts/2_effects_of_ssp_on_mortality/2_non_linear_effects_plots.R",
                ),
            ],
        ),
        (
            "4. Prediction analysis",
            [
                ("py", "scripts/3_predicting_mortality_with_ssps/1_added_value.py"),
                (
                    "py",
                    "scripts/3_predicting_mortality_with_ssps/2_information_substitution.py",
                ),
                ("r", "scripts/3_predicting_mortality_with_ssps/1_added_value_plots.R"),
                (
                    "r",
                    "scripts/3_predicting_mortality_with_ssps/2_information_substitution_plots.R",
                ),
            ],
        ),
        (
            "5. Bias drivers",
            [
                ("py", "scripts/4_drivers_of_ssps_and_mortality/1_OSP_predictions.py"),
                ("py", "scripts/4_drivers_of_ssps_and_mortality/2_SSP_predictions.py"),
                ("r", "scripts/4_drivers_of_ssps_and_mortality/3_rank_regression.R"),
            ],
        ),
        (
            "6. Appendix analyses",
            [
                ("py", "scripts/5_appendix/2_region_effects.py"),
                ("py", "scripts/5_appendix/3_region_non_linear_effects.py"),
                ("py", "scripts/5_appendix/4_focal_points.py"),
                ("r", "scripts/5_appendix/1_lpm_diagnostics.R"),
                ("r", "scripts/5_appendix/2_region_effects_plot.R"),
                ("r", "scripts/5_appendix/3_region_non_linear_effects_plots.R"),
                ("r", "scripts/5_appendix/4_focal_points_plot.R"),
            ],
        ),
    ]

    for title, cmds in commands:
        if skip_data_prep and title.startswith("1. Prepare data"):
            step(f"1. Prepare data (skipped)")
            continue
        step(title)
        for kind, path in cmds:
            if kind == "py":
                run("uv", "run", "python", path)
            elif kind == "r":
                run(rscript, path)
            else:
                fail(f"Unknown command kind: {kind!r}")
        log_done(title[3:] + " completed")

    log_done("Pipeline completed successfully. Please check /out for results.")


# Main -----------------------------------------------------------------------
def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-restore", action="store_true")
    parser.add_argument("--skip-data-prep", action="store_true")
    args = parser.parse_args()

    # Load Rscript path from .env and set working directory to repo root
    repo_root = Path(__file__).resolve().parent
    os.chdir(repo_root)
    load_dotenv(repo_root / ".env")
    rscript = os.environ.get("RSCRIPT", "Rscript")

    # Log start and restore dependencies
    print()
    header("Starting analysis pipeline...")
    print()
    if not args.no_restore:
        restore(repo_root, rscript)
    else:
        info("Skipping dependency restore (--no-restore)")

    # Run pipeline
    run_pipeline(rscript, args.skip_data_prep)


if __name__ == "__main__":
    main()
