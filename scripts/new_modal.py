"""
FlashInfer-Bench Modal Cloud Benchmark Runner.

Mirrors the official MLSys 2026 evaluation pipeline as closely as possible:
  - Uses the official CI Docker image (CUDA 13.2, PyTorch 2.12, Triton 3.6)
  - Per-track BenchmarkConfig matches official CLI flags exactly
  - Baselines loaded directly from the contest dataset (solutions/baseline/)
    rather than a separate JSON file

NOTE: GPU clocks cannot be locked on Modal. Official evaluation uses locked
clocks (`nvidia-smi -ac 3996,1965`) on bare metal. Modal results should be
treated as directional only — use official bi-weekly evaluations for rankings.

Setup (one-time):
    modal setup
    modal volume create flashinfer-trace
    modal volume put flashinfer-trace /path/to/mlsys26-contest/

Usage:
    # Benchmark your solution only
    modal run scripts/run_modal.py

    # Benchmark your solution AND the official FlashInfer baseline side-by-side
    modal run scripts/run_modal.py --compare-baseline
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import modal
from flashinfer_bench import Benchmark, BenchmarkConfig, Solution, TraceSet

app = modal.App("flashinfer-bench")

trace_volume = modal.Volume.from_name("flashinfer-trace", create_if_missing=True)

MOUNT_PATH     = "/data"
TRACE_SET_PATH = "/data/mlsys26-contest"

# ── Official CI image — matches bare-metal eval environment exactly ───────────
# CUDA 13.2 | PyTorch 2.12.0 | Triton 3.6.0
#
# The CI image ships FlashInfer but NOT flashinfer-bench, so we install it
# from source into the existing conda py312 environment.
image = (
    modal.Image.from_registry(
        "flashinfer/flashinfer-ci-cu132:20260401-2c675fb",
    )
    .run_commands(
        "git clone https://github.com/flashinfer-ai/flashinfer-bench.git /flashinfer-bench "
        "&& cd /flashinfer-bench && pip install -v -e ."
    )
    .env({"TORCH_CUDA_ARCH_LIST": "10.0a"})
)

# ── Per-definition configs matching official `flashinfer-bench run` flags ─────
#
# Definition                                                  warmup  iters  trials  atol   rtol   ratio
# moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048   3    100     5    1.0   0.30   0.90
# dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64             3    100     5    (default)
# dsa_topk_indexer_fp8_h64_d128_topk2048_ps64                     3    100     5    (default)
# gdn_decode_qk4_v8_d128_k_last                                   3    100     5    (default)
# gdn_prefill_qk4_v8_d128_k_last                                  1      5     3    (default)
#
# Baseline solution names as stored in the contest dataset under solutions/baseline/
DEFINITION_META = {
    "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048": {
        "config":   BenchmarkConfig(warmup_runs=3, iterations=100, num_trials=5),
        "atol":     1.0,
        "rtol":     0.30,
        "required_matched_ratio": 0.90,
        "baseline": "flashinfer_wrapper_9sdjf3",
    },
    "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64": {
        "config":   BenchmarkConfig(warmup_runs=3, iterations=100, num_trials=5),
        "baseline": "flashinfer_wrapper_5af199",
    },
    "dsa_topk_indexer_fp8_h64_d128_topk2048_ps64": {
        "config":   BenchmarkConfig(warmup_runs=3, iterations=100, num_trials=5),
        "baseline": "flashinfer_deepgemm_wrapper_2ba145",
    },
    "gdn_decode_qk4_v8_d128_k_last": {
        "config":   BenchmarkConfig(warmup_runs=3, iterations=100, num_trials=5),
        "baseline": "flashinfer_wrapper_9b7f1e",
    },
    "gdn_prefill_qk4_v8_d128_k_last": {
        "config":   BenchmarkConfig(warmup_runs=1, iterations=5, num_trials=3),
        "baseline": "flashinfer_wrapper_123ca6",
    },
}


def _build_trace_set(
    trace_set: TraceSet,
    definition_name: str,
    solutions: list[Solution],
) -> TraceSet:
    """Assemble a minimal TraceSet containing only the given definition and solutions."""
    definition = trace_set.definitions[definition_name]
    workloads  = trace_set.workloads.get(definition_name, [])
    if not workloads:
        raise ValueError(f"No workloads found for definition '{definition_name}'")
    return TraceSet(
        root=trace_set.root,
        definitions={definition_name: definition},
        solutions={definition_name: solutions},
        workloads={definition_name: workloads},
        traces={definition_name: []},
    )


@app.function(
    image=image,
    gpu="B200:1",
    timeout=3600,
    volumes={MOUNT_PATH: trace_volume},
)
def run_benchmark(your_solution: Solution, compare_baseline: bool = False) -> dict:
    """
    Run benchmark on a Modal B200 and return per-workload results.

    If compare_baseline=True, also benchmarks the official FlashInfer baseline
    solution for the same definition (loaded from the contest dataset).
    """
    import os
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0a")

    definition_name = your_solution.definition
    if definition_name not in DEFINITION_META:
        raise ValueError(
            f"Unknown definition '{definition_name}'. "
            f"Known: {list(DEFINITION_META.keys())}"
        )

    meta   = DEFINITION_META[definition_name]
    config = meta["config"]

    trace_set = TraceSet.from_path(TRACE_SET_PATH)
    if definition_name not in trace_set.definitions:
        raise ValueError(
            f"Definition '{definition_name}' not found in dataset at {TRACE_SET_PATH}"
        )

    solutions_to_run = [your_solution]

    # ── Load official baseline from the contest dataset ───────────────────────
    if compare_baseline:
        baseline_name     = meta["baseline"]
        dataset_solutions = trace_set.solutions.get(definition_name, [])
        baseline_solution = next(
            (s for s in dataset_solutions if s.name == baseline_name), None
        )
        if baseline_solution is None:
            raise ValueError(
                f"Baseline '{baseline_name}' not found in dataset solutions for "
                f"'{definition_name}'. "
                f"Available: {[s.name for s in dataset_solutions]}"
            )
        solutions_to_run.append(baseline_solution)
        print(f"  Loaded baseline: {baseline_name}")

    bench_trace_set = _build_trace_set(trace_set, definition_name, solutions_to_run)
    benchmark       = Benchmark(bench_trace_set, config)
    result_trace_set = benchmark.run_all(dump_traces=True)

    traces = result_trace_set.traces.get(definition_name, [])

    results = {}
    error_logged = False
    for trace in traces:
        if not trace.evaluation:
            continue

        sol_name = (
            trace.solution if isinstance(trace.solution, str)
            else trace.solution.name
        )
        wl_uuid = trace.workload.uuid
        status  = trace.evaluation.status.value

        entry = {"status": status}

        if status in ("COMPILE_ERROR", "RUNTIME_ERROR") and not error_logged:
            entry["error_log"]       = getattr(trace.evaluation, "log", None)
            entry["error_eval_repr"] = repr(trace.evaluation)
            error_logged = True

        if trace.evaluation.performance:
            p = trace.evaluation.performance
            entry["latency_ms"]           = p.latency_ms
            entry["reference_latency_ms"] = p.reference_latency_ms
            entry["speedup_factor"]       = p.speedup_factor

        if trace.evaluation.correctness:
            c = trace.evaluation.correctness
            entry["max_abs_error"] = c.max_absolute_error
            entry["max_rel_error"] = c.max_relative_error

        results.setdefault(sol_name, {})[wl_uuid] = entry

    return results


def print_results(results: dict) -> dict:
    """Print benchmark results and return a pass/fail summary."""
    import statistics

    summary       = {}
    solution_names = list(results.keys())

    for sol_name, traces in results.items():
        total  = len(traces)
        passed = sum(1 for r in traces.values() if r.get("status") == "PASSED")
        failed = total - passed
        summary[sol_name] = {"passed": passed, "total": total, "failed": failed}

        print(f"\n{'='*60}")
        print(f"  {sol_name}")
        print(f"  PASSED: {passed}/{total}   FAILED: {failed}/{total}")
        print(f"{'='*60}")

        latencies     = []
        error_printed = False

        for wl_uuid, result in traces.items():
            status = result.get("status")
            print(f"  {wl_uuid[:8]}...: {status}", end="")

            if result.get("latency_ms") is not None:
                lat = result["latency_ms"]
                latencies.append(lat)
                print(f" | {lat:.3f} ms", end="")

            if result.get("speedup_factor") is not None:
                print(f" | {result['speedup_factor']:.2f}x vs ref", end="")

            if result.get("max_abs_error") is not None:
                print(
                    f" | abs_err={result['max_abs_error']:.2e}"
                    f", rel_err={result.get('max_rel_error', 0):.2e}",
                    end="",
                )

            print()

            if not error_printed and result.get("error_log"):
                print(f"\n{'='*60}")
                print(f"FIRST ERROR LOG ({status}):")
                print(result["error_log"])
                print(f"{'='*60}\n")
                error_printed = True
            elif not error_printed and result.get("error_eval_repr"):
                print(f"\n{'='*60}")
                print(f"FIRST ERROR REPR ({status}):")
                print(result["error_eval_repr"])
                print(f"{'='*60}\n")
                error_printed = True

        if latencies:
            latencies.sort()
            mid = len(latencies) // 2
            print(f"\n  Latency summary ({len(latencies)} workloads):")
            print(f"    mean = {statistics.mean(latencies):.3f} ms")
            print(f"    p50  = {latencies[mid]:.3f} ms")
            print(f"    p95  = {latencies[int(len(latencies) * 0.95)]:.3f} ms")
            print(f"    min  = {latencies[0]:.3f} ms")
            print(f"    max  = {latencies[-1]:.3f} ms")

    # ── Head-to-head: your kernel vs official baseline ────────────────────────
    if len(solution_names) >= 2:
        your_name   = solution_names[0]
        your_traces = results[your_name]

        for other_name in solution_names[1:]:
            other_traces = results[other_name]
            shared       = sorted(set(your_traces) & set(other_traces))

            print(f"\n{'='*60}")
            print(f"  HEAD-TO-HEAD: {your_name}")
            print(f"       vs baseline: {other_name}")
            print(f"{'='*60}")

            ratios = []
            wins   = 0
            for wl_uuid in shared:
                your_lat  = your_traces[wl_uuid].get("latency_ms")
                other_lat = other_traces[wl_uuid].get("latency_ms")
                if your_lat is None or other_lat is None:
                    print(f"  {wl_uuid[:8]}...: SKIP (missing latency)")
                    continue

                ratio = other_lat / your_lat
                ratios.append(ratio)
                won = ratio > 1.0
                if won:
                    wins += 1

                print(
                    f"  {wl_uuid[:8]}...: "
                    f"yours={your_lat:.3f} ms  baseline={other_lat:.3f} ms  "
                    f"ratio={ratio:.3f}x  {'WIN ✓' if won else 'LOSS ✗'}"
                )

            if ratios:
                mean_ratio = sum(ratios) / len(ratios)
                print(f"\n  Workloads compared : {len(ratios)}")
                print(f"  Wins               : {wins}/{len(ratios)}  ({wins/len(ratios)*100:.1f}%)")
                print(
                    f"  Mean speedup ratio : {mean_ratio:.3f}x  "
                    f"({'faster' if mean_ratio > 1 else 'slower'} than baseline)"
                )

    return summary


@app.local_entrypoint()
def main(compare_baseline: bool = False):
    """
    Pack solution and run benchmark on Modal B200.

    Pass --compare-baseline to also run the official FlashInfer baseline from
    the contest dataset and print a head-to-head comparison.
    """
    from scripts.pack_solution import pack_solution

    print("Packing solution from source files...")
    solution_path = pack_solution()

    print("\nLoading your solution...")
    your_solution = Solution.model_validate_json(solution_path.read_text())
    definition    = your_solution.definition

    if definition not in DEFINITION_META:
        print(f"\nERROR: Definition '{definition}' is not a known contest track.")
        print(f"Known tracks: {list(DEFINITION_META.keys())}")
        raise SystemExit(1)

    meta = DEFINITION_META[definition]
    print(f"  Name      : {your_solution.name}")
    print(f"  Definition: {definition}")
    print(f"  Config    : warmup={meta['config'].warmup_runs}, "
          f"iterations={meta['config'].iterations}, "
          f"trials={meta['config'].num_trials}")
    if "atol" in meta:
        print(f"  Tolerance : atol={meta['atol']}, rtol={meta['rtol']}, "
              f"required_ratio={meta['required_matched_ratio']}")
    if compare_baseline:
        print(f"  Baseline  : {meta['baseline']} (loaded from dataset)")

    print(f"\n⚠  NOTE: Modal does not lock GPU clocks. Official evaluation uses")
    print(f"   locked clocks on bare metal — treat these results as directional.")
    print(f"\nRunning on Modal B200...")

    results = run_benchmark.remote(your_solution, compare_baseline=compare_baseline)

    if not results:
        print("No results returned!")
        return

    summary    = print_results(results)
    any_failed = any(s["failed"] > 0 for s in summary.values())

    if any_failed:
        for sol_name, s in summary.items():
            if s["failed"] > 0:
                print(f"\nFAIL: {s['failed']} workload(s) failed for '{sol_name}'")
        raise SystemExit(1)

    print("\nPASS: all workloads passed.")