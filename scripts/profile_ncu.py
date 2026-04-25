"""
NCU Profile — current T1#1+T1#3 GDN Prefill kernel on Modal B200.

Goal: answer the questions V4 §8 identified as gates for Tier 2+:
  1. What is HBM utilization % on long-seq workloads? (roofline check)
  2. What is tensor-core utilization %? (compute vs stall)
  3. Are warps stalling on barriers / membars / scoreboards?
  4. Is there SMEM bank-conflict pressure from the fp32 state tile?
  5. What's the split between Triton gate/beta kernel and CuTe GDN kernel?

Approach: mount the solution directory into a Modal container, load one
short and one long workload's safetensors directly, call `main.py::run`
three times wrapped in cudaProfilerStart/Stop, profile under ncu.

Usage (from flashinfer-bench-starter-kit/):
    modal run scripts/profile_ncu.py            # profile short + long
    modal run scripts/profile_ncu.py --tag short
    modal run scripts/profile_ncu.py --tag long
"""

import sys
from pathlib import Path
import modal

PROJECT_ROOT = Path(__file__).parent.parent  # flashinfer-bench-starter-kit
sys.path.insert(0, str(PROJECT_ROOT))

app = modal.App("gdn-prefill-ncu")
trace_volume = modal.Volume.from_name("flashinfer-trace", create_if_missing=True)

MOUNT_PATH = "/data"
BLOB_DIR = "/data/mlsys26-contest/blob/workloads/gdn/gdn_prefill_qk4_v8_d128_k_last"

# Mount solution/python so the driver can `import main`.
SOLUTION_LOCAL = PROJECT_ROOT / "solution" / "python"

image = (
    modal.Image.from_registry(
        "flashinfer/flashinfer-ci-cu132:20260401-2c675fb"
    )
    .run_commands(
        "pip install git+https://github.com/flashinfer-ai/flashinfer-bench.git",
        # NCU may or may not be present in the CI image — add if missing.
        "which ncu || (apt-get update && apt-get install -y --no-install-recommends "
        "cuda-nsight-compute-13-2 || true)",
    )
    .env({"TORCH_CUDA_ARCH_LIST": "10.0a"})
    .add_local_dir(str(SOLUTION_LOCAL), "/solution")
)


@app.function(
    image=image,
    gpu="B200:1",
    timeout=1800,  # 30 min — NCU is slow, especially multi-kernel
    volumes={MOUNT_PATH: trace_volume},
)
def profile_with_ncu(tag: str) -> dict:
    """Run 3 launches under ncu for the requested workload tag.

    tag: "short" (p10 by total_seq_len) or "long" (p90).
    """
    import os
    import subprocess
    import textwrap
    from pathlib import Path

    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0a")

    # Sanity — which ncu?
    ncu_which = subprocess.run(["which", "ncu"], capture_output=True, text=True)
    print(f"[setup] which ncu: rc={ncu_which.returncode}, stdout={ncu_which.stdout.strip()}")
    if ncu_which.returncode != 0:
        print("[setup] ncu not found — attempting ls /usr/local/cuda*/bin/ncu")
        ls_res = subprocess.run(
            ["bash", "-lc", "ls /usr/local/cuda*/bin/ncu 2>/dev/null || ls /opt/nvidia/nsight-compute/*/ncu 2>/dev/null || true"],
            capture_output=True, text=True,
        )
        print("[setup]", ls_res.stdout)

    driver = textwrap.dedent(f'''
        import os, sys, time
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0a")
        sys.path.insert(0, "/solution")

        import torch
        import safetensors.torch as st
        from pathlib import Path

        # Re-create main.py::run inline with absolute imports, since the
        # packed main.py uses relative imports that only work when loaded
        # as part of a package.
        from gate_beta_fused import fused_gate_beta
        from gdn_blackwell.gdn import chunk_gated_delta_rule

        def run(q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale):
            g, beta = fused_gate_beta(A_log, a, dt_bias, b)
            varlen = cu_seqlens is not None and q.dim() == 3
            if varlen:
                q = q.unsqueeze(0)
                k = k.unsqueeze(0)
                v = v.unsqueeze(0)
            output, new_state = chunk_gated_delta_rule(
                q=q, k=k, v=v, g=g, beta=beta, scale=None,
                initial_state=state, output_final_state=True,
                cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=False,
            )
            if varlen:
                output = output.squeeze(0)
            return output, new_state

        BLOB_DIR = "{BLOB_DIR}"
        TAG = "{tag}"

        # Collect all workload safetensors files, sorted by a robust
        # size proxy (file size) which correlates with total_seq_len.
        files = sorted(Path(BLOB_DIR).glob("*.safetensors"))
        files_sized = [(f, f.stat().st_size) for f in files]
        files_sized.sort(key=lambda x: x[1])

        if TAG == "short":
            picked = files_sized[len(files_sized) // 10]   # ~p10 by size
        elif TAG == "long":
            picked = files_sized[-len(files_sized) // 10]  # ~p90 by size
        else:
            picked = files_sized[len(files_sized) // 2]    # median
        print(f"[driver] Selected workload: {{picked[0].name}} ({{picked[1]}} bytes, tag={{TAG}})")

        inputs = st.load_file(str(picked[0]))
        print(f"[driver] Workload tensor keys: {{sorted(list(inputs.keys()))}}")
        for kk, vv in inputs.items():
            print(f"  {{kk}}: shape={{list(vv.shape)}} dtype={{vv.dtype}}")

        # Move to CUDA
        cuda_inputs = {{}}
        for kk, vv in inputs.items():
            cuda_inputs[kk] = vv.cuda() if hasattr(vv, "cuda") else vv
        # scale is a scalar (may not be in safetensors; fall back to default)
        if "scale" not in cuda_inputs:
            cuda_inputs["scale"] = None

        # Report seq info
        cu = cuda_inputs.get("cu_seqlens")
        if cu is not None:
            total_seq_len = int(cu[-1].item())
            num_seqs = int(cu.shape[0] - 1)
            print(f"[driver] total_seq_len={{total_seq_len}}, num_seqs={{num_seqs}}")

        # Warmup (compile cache + caching allocator warmup)
        for i in range(3):
            t0 = time.time()
            out, new_state = run(**cuda_inputs)
            torch.cuda.synchronize()
            print(f"[driver] warmup {{i}}: {{(time.time()-t0)*1000:.3f}} ms")

        # Profiled region
        print("[driver] cudaProfilerStart")
        torch.cuda.cudart().cudaProfilerStart()
        for i in range(3):
            out, new_state = run(**cuda_inputs)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        print("[driver] cudaProfilerStop  — done")
    ''')

    Path("/tmp/driver.py").write_text(driver)

    # Curated metrics — covers V4 §8's five questions.
    metrics = ",".join([
        # Time / activity
        "gpu__time_duration.sum",
        "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
        # Tensor pipe
        "sm__inst_executed_pipe_tensor.sum",
        "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed",
        # HBM
        "dram__bytes.sum",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        # L2
        "lts__t_sectors.sum",
        # Stall reasons
        "smsp__average_warps_issue_stalled_barrier.ratio",
        "smsp__average_warps_issue_stalled_membar.ratio",
        "smsp__average_warps_issue_stalled_short_scoreboard.ratio",
        "smsp__average_warps_issue_stalled_long_scoreboard.ratio",
        "smsp__average_warps_issue_stalled_dispatch_stall.ratio",
        # SMEM bank conflicts (for fp32 state tile risk flagged in D2)
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
        # Occupancy
        "sm__warps_active.avg.pct_of_peak_sustained_active",
    ])

    cmd = [
        "ncu",
        "--csv",
        "--page", "raw",
        "--target-processes", "all",
        "--metrics", metrics,
        "--profile-from-start", "off",
        "python", "/tmp/driver.py",
    ]

    print(f"[ncu] Running (tag={tag}):", " ".join(cmd[:5]), "...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    print(f"[ncu] returncode = {result.returncode}")

    return {
        "tag": tag,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
    }


@app.local_entrypoint()
def main(tag: str = "both"):
    """
    tag: 'short', 'long', or 'both' (default). 'both' runs the profile twice.
    """
    tags = ["short", "long"] if tag == "both" else [tag]

    for t in tags:
        print("=" * 78)
        print(f"NCU PROFILE — GDN Prefill — tag={t}")
        print("=" * 78)
        result = profile_with_ncu.remote(t)
        out_path = Path(f"/tmp/ncu_{t}.csv")
        err_path = Path(f"/tmp/ncu_{t}.err")
        out_path.write_text(result["stdout"])
        err_path.write_text(result["stderr"])
        print(f"[saved] {out_path} ({len(result['stdout'])} chars)")
        print(f"[saved] {err_path} ({len(result['stderr'])} chars)")

        print()
        print("STDOUT (first 200 lines):")
        for line in result["stdout"].splitlines()[:200]:
            print(line)
        print()
        print("STDERR (last 80 lines):")
        for line in result["stderr"].splitlines()[-80:]:
            print(line)
        print()
