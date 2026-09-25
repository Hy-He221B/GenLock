# 脚本作用：提供训练启动前的 GPU 显存预检查，避免在显存不足或 NVML 异常时盲目启动。
# 前置调用：由 dualkey.frontend.namespace.common.build.prepare_cuda_environment 在绑定 CUDA 之前调用。
# 后续调用：按需解析 GPU 列表、查询 nvidia-smi，并在显存不足时抛出明确错误。

import os
import subprocess


def _parse_gpu_id_list(gpu_ids):
    # 函数作用：把逗号分隔的 GPU 字符串解析成整数列表；前置调用：由 _preflight_gpu_memory_check 调用；后续调用：返回待检查的物理 GPU 编号。
    if not str(gpu_ids).strip():
        return []
    parsed = []
    for token in str(gpu_ids).split(","):
        token = token.strip()
        if not token:
            continue
        parsed.append(int(token))
    return parsed


def _query_gpu_memory_mib(timeout_seconds=10.0):
    """
    Input: optional nvidia-smi timeout in seconds.
    Output: per-GPU memory rows keyed by physical GPU index.
    Core logic: query NVML only when the caller explicitly enabled this path.
    Side effects: launches one bounded nvidia-smi process.
    """
    # 函数作用：通过一次有超时的 nvidia-smi 查询读取每张 GPU 显存；前置调用：由 _preflight_gpu_memory_check 调用；后续调用：启动子进程并返回显存字典。
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=max(1.0, float(timeout_seconds)))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "GPU preflight nvidia-smi query timed out. The driver/NVML path may be unhealthy; "
            "do not retry with tighter polling until the server GPU state is checked."
        ) from exc
    except FileNotFoundError as exc:
        raise RuntimeError("GPU preflight failed: nvidia-smi is not available on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        raise RuntimeError(f"GPU preflight nvidia-smi query failed: {stderr}") from exc
    rows = {}
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx, total, used, free = parts
        rows[int(idx)] = {
            "total_mib": int(total),
            "used_mib": int(used),
            "free_mib": int(free),
        }
    return rows


def _preflight_gpu_memory_check(gpu_ids, min_gpu_free_gib, enable_nvidia_smi=0):
    """
    Input: selected GPU ids, required free memory, and an explicit NVML enable switch.
    Output: raises when enabled and selected GPUs lack memory.
    Core logic: avoid calling nvidia-smi by default; launcher guards use /dev holders instead.
    Side effects: optionally prints one skip line or launches one nvidia-smi query.
    """
    # 函数作用：按投影值和环境开关执行显存门禁；前置调用：prepare_cuda_environment；后续调用：解析 GPU 列表并按需执行有界查询。
    selected = _parse_gpu_id_list(gpu_ids)
    if not selected:
        return
    need_gib = float(min_gpu_free_gib)
    if need_gib <= 0.0:
        return

    allow_env = os.environ.get("GPU_PREFLIGHT_ALLOW_NVIDIA_SMI", "0").strip().lower()
    allow_arg = str(enable_nvidia_smi).strip().lower()
    if allow_env not in {"1", "true", "yes", "on"} and allow_arg not in {"1", "true", "yes", "on"}:
        print(
            "[gpu_preflight] skipped nvidia-smi memory check; "
            "set --enable_gpu_preflight_nvidia_smi 1 or GPU_PREFLIGHT_ALLOW_NVIDIA_SMI=1 to enable it."
        )
        return

    timeout_seconds = os.environ.get("GPU_PREFLIGHT_NVIDIA_SMI_TIMEOUT_SECONDS", "10")
    gpu_mem = _query_gpu_memory_mib(timeout_seconds=timeout_seconds)
    need_mib = int(need_gib * 1024)
    bad = []
    lines = []
    for idx in selected:
        if idx not in gpu_mem:
            bad.append(idx)
            lines.append(f"GPU {idx}: unavailable from nvidia-smi")
            continue
        info = gpu_mem[idx]
        lines.append(
            f"GPU {idx}: total={info['total_mib']} MiB, used={info['used_mib']} MiB, free={info['free_mib']} MiB"
        )
        if info["free_mib"] < need_mib:
            bad.append(idx)

    if bad:
        raise RuntimeError(
            "GPU preflight failed: selected GPUs do not have enough free memory.\n"
            + "\n".join(lines)
            + f"\nRequired free memory per GPU: >= {need_mib} MiB ({need_gib:.1f} GiB)."
        )
