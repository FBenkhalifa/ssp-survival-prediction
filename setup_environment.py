#!/usr/bin/env python3
import os
import re
import sys
import subprocess
from pathlib import Path
from shutil import which


# Print style ---------------------------------------------------------------------------------------
C_RESET = "\033[0m"
C_BOLD = "\033[1m"
C_HEADER = "\033[38;5;45m"
C_DIM = "\033[2m"
C_INFO = "\033[38;5;39m"
C_SUCCESS = "\033[38;5;42m"
C_ERROR = "\033[38;5;196m"


def header(msg):
    print(f"\n{C_HEADER}{C_BOLD}{msg}{C_RESET}")


def step(msg):
    print(f"{C_INFO}›{C_RESET}  {C_HEADER}{C_BOLD}{msg}{C_RESET}")


def info(msg):
    print(f"{C_INFO}ℹ{C_RESET} {msg}")


def ok(msg):
    print(f"{C_SUCCESS}✔{C_RESET}  {C_DIM}{msg}{C_RESET}")


def fail(msg):
    sys.exit(f"{C_ERROR}✖ {msg}{C_RESET}.")


def log_done(msg):
    print(f"\n{C_SUCCESS}{C_BOLD}✔  {msg}{C_RESET}\n")


# Helpers--------------------------------------------------------------------------------------
def run(*cmd, cwd: Path = None, quiet: bool = False) -> str:
    if not quiet:
        info("Running: " + " ".join(cmd))
    p = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        text=True,
        stdout=subprocess.PIPE if quiet else None,
        stderr=subprocess.STDOUT if quiet else None,
    )
    return (p.stdout or "").strip()


def load_dotenv(path: Path):
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)  # do NOT overwrite


def require_cmd(cmd: str):
    if which(cmd) is None:
        fail(f"Missing command: {cmd}")


def r_version(rscript: str) -> str:
    out = run(rscript, "--version", quiet=True)
    m = re.search(r"version\s+(\d+\.\d+\.\d+)", out)
    if not m:
        fail("Could not parse R version from `Rscript --version`.")
    return m.group(1)


# Main ---------------------------------------------------------------------------------------
def main():
    repo_root = Path(__file__).resolve().parent
    os.chdir(repo_root)

    header("Setting up the environment...")

    if not (repo_root / "pyproject.toml").exists():
        fail("pyproject.toml not found. Run from the project root.")

    load_dotenv(repo_root / ".env")

    rscript = os.environ.get("RSCRIPT", "Rscript")

    # Setup python environment
    step("Step 1 — Python environment")
    require_cmd("uv")
    ok(f"uv is installed: {which('uv')}")
    info("Installing Python dependencies (uv sync)")
    run("uv", "sync")
    ok("Python dependencies installed successfully")
    log_done("Python environment setup completed")

    # Setup R environment
    step("Step 2 — R environment")
    if not (repo_root / "renv.lock").exists():
        fail("renv.lock not found. This repository requires renv.lock.")
    require_cmd(rscript)
    info(f"Using Rscript: {which(rscript)}")
    ver = r_version(rscript)
    if not ver.startswith("4.2."):
        fail(f"R 4.2.x required, but found R {ver}.")
    ok("R 4.2.x found")
    info("Ensuring renv is installed")
    run(
        rscript,
        "-e",
        "if (!requireNamespace('renv', quietly=TRUE)) "
        "install.packages('renv', repos='https://cloud.r-project.org')",
        cwd=repo_root,
        quiet=True,
    )
    ok("renv available")
    info("Restoring R packages (renv::restore)")
    run(rscript, "-e", "renv::restore(prompt=FALSE)", cwd=repo_root)
    ok("R packages restored successfully")
    log_done("R environment setup completed")

    # Final notes
    log_done("Setup completed!")
    info("Next steps:")
    print("  1. Download SHARE dataset (see README.md)")
    print("  2. Reproduce results via: python reproduce.py")


if __name__ == "__main__":
    main()
