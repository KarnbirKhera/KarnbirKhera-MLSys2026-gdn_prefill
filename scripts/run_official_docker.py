"""
FlashInfer-Bench Modal Cloud Benchmark Runner — Official Contest Image.

Uses the exact Docker image and CLI command from EVALUATION.md to test
your solution on NVIDIA B200 GPUs via Modal.

Usage:
    modal run scripts/run_official_docker.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import modal

app = modal.App("flashinfer-official-docker")

trace_volume = modal.Volume.from_name("flashinfer-trace", create_if_missing=True)

MOUNT_PATH     = "/data"
TRACE_SET_PATH = "/data/mlsys26-contest"

# Exact image from EVALUATION.md — no modifications
image = modal.Image.from_registry("flashinfer/flashinfer-ci-cu132:20260401-2c675fb")


@app.function(image=image, gpu="B200:1", timeout=3600, volumes={MOUNT_PATH: trace_volume})
def run_benchmark(solution_json: str):
    import subprocess

    # Search everywhere for flashinfer-bench
    r1 = subprocess.run(["find", "/", "-name", "flashinfer*", "-not", "-path", "*/proc/*"], 
                       capture_output=True, text=True, timeout=30)
    print("All flashinfer files:")
    print(r1.stdout)

    # Check if it's a python entry point in site-packages
    r2 = subprocess.run(["find", "/opt/conda/envs/py312/lib", "-name", "*.dist-info", "-type", "d"],
                       capture_output=True, text=True)
    for line in r2.stdout.splitlines():
        if "flash" in line.lower() or "bench" in line.lower():
            print(line)


@app.local_entrypoint()
def main():
    from scripts.pack_solution import pack_solution

    print("Packing solution from source files...")
    solution_path = pack_solution()

    print("\nRunning in OFFICIAL contest image: flashinfer/flashinfer-ci-cu132:20260401-2c675fb")
    run_benchmark.remote(solution_path.read_text())