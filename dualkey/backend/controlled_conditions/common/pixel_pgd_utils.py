# 脚本作用：提供 LLaVA 视觉触发 PGD cache 的 ID 收集、缺失检查、分片生成和 worker 汇总工具。
# 前置调用：由 PGD_Attack.py、训练预检流程和离线 cache 生成流程传入 dataloader、args 与 cache 目录。
# 后续调用：驱动 VisualTriggerGenerator 批量生成 `{id}.pt` cache，并向训练入口报告缺失或生成结果。

import os
import gc
import json
import traceback
import torch
from pathlib import Path
from types import SimpleNamespace
from tqdm import tqdm


_CPU_THREAD_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_DYNAMIC",
    "MKL_DYNAMIC",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "KMP_AFFINITY",
)


def resolve_pgd_execution_device(requested_device, cuda_available):
    """Resolve an explicit CPU/CUDA request without allowing CUDA auto-detection to override CPU."""
    raw = str(requested_device or "cuda").strip().lower()
    if raw == "cpu" or raw.startswith("cpu:"):
        return "cpu"
    if raw == "cuda" or raw.startswith("cuda:"):
        return raw if bool(cuda_available) else "cpu"
    raise ValueError(f"unsupported PGD device: {requested_device!r}; expected cpu or cuda[:index]")


def _parse_linux_cpu_list(value):
    """Input a Linux cpulist string; output sorted unique CPU ids; no side effects."""
    cpu_ids = set()
    for token in str(value or "").split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"invalid CPU range: {token!r}")
            cpu_ids.update(range(start, end + 1))
        else:
            cpu_ids.add(int(token))
    return tuple(sorted(cpu_ids))


def _available_cpu_ids():
    """Return CPUs available to this process, honoring any scheduler affinity mask."""
    if hasattr(os, "sched_getaffinity"):
        return tuple(sorted(int(cpu_id) for cpu_id in os.sched_getaffinity(0)))
    return tuple(range(max(1, int(os.cpu_count() or 1))))


def _read_numa_cpu_groups(allowed_cpu_ids):
    """Return NUMA-local CPU groups intersected with the current affinity mask."""
    allowed = set(int(cpu_id) for cpu_id in allowed_cpu_ids)
    groups = []
    node_root = Path("/sys/devices/system/node")
    for cpulist_path in sorted(node_root.glob("node[0-9]*/cpulist")):
        try:
            group = tuple(cpu_id for cpu_id in _parse_linux_cpu_list(cpulist_path.read_text().strip()) if cpu_id in allowed)
        except (OSError, ValueError):
            continue
        if group:
            groups.append(group)
    return tuple(groups)


def _physical_cpu_ids(allowed_cpu_ids):
    """Select one allowed logical CPU per physical core; read Linux topology only."""
    allowed = set(allowed_cpu_ids)
    selected = set()
    for cpu_id in sorted(allowed):
        try:
            path = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/topology/thread_siblings_list")
            siblings = set(_parse_linux_cpu_list(path.read_text())) & allowed
        except (OSError, ValueError):
            siblings = {cpu_id}
        selected.add(min(siblings or {cpu_id}))
    return tuple(sorted(selected))


def _partition_cpu_groups(groups, worker_count):
    """Split NUMA groups into disjoint workers, covering every selected CPU; no side effects."""
    if worker_count <= len(groups):
        return [tuple(sorted(cpu for group in groups[index::worker_count] for cpu in group))
                for index in range(worker_count)]
    counts = [1] * len(groups)
    for _ in range(worker_count - len(groups)):
        index = max((i for i, group in enumerate(groups) if counts[i] < len(group)),
                    key=lambda i: len(groups[i]) / counts[i])
        counts[index] += 1
    return [tuple(group[index * len(group) // count:(index + 1) * len(group) // count])
            for group, count in zip(groups, counts) for index in range(count)]


def build_cpu_worker_plan(item_count, requested_workers=0):
    """
    Input pending item count and optional worker override.
    Output NUMA-aware CPU worker descriptors.
    Core logic uses physical cores and targets 12 cores per NUMA-local worker.
    Side effects: reads Linux CPU topology and environment overrides.
    """
    item_count = int(item_count)
    if item_count <= 0:
        return []
    allowed = _available_cpu_ids()
    if not allowed:
        allowed = (0,)
    if os.environ.get("DUALKEY_PGD_CPU_USE_SMT", "0") != "1":
        allowed = _physical_cpu_ids(allowed)
    numa_groups = _read_numa_cpu_groups(allowed) or (allowed,)
    env_workers = int(os.environ.get("DUALKEY_PGD_CPU_WORKERS", "0") or 0)
    worker_override = int(requested_workers or env_workers or 0)
    if worker_override > 0:
        worker_count = min(item_count, worker_override, len(allowed))
    else:
        worker_count = min(item_count, sum(max(1, (len(group) + 11) // 12) for group in numa_groups))

    affinity_groups = _partition_cpu_groups(numa_groups, worker_count)

    thread_override = int(os.environ.get("DUALKEY_PGD_CPU_THREADS_PER_WORKER", "0") or 0)
    plan = []
    for worker_index, affinity in enumerate(affinity_groups):
        if not affinity:
            continue
        threads = min(len(affinity), thread_override) if thread_override > 0 else len(affinity)
        plan.append(
            {
                "worker_index": int(worker_index),
                "affinity": tuple(int(cpu_id) for cpu_id in affinity),
                "threads": max(1, int(threads)),
            }
        )
    return plan


def cpu_thread_environment(thread_count):
    """Return OpenMP/MKL environment values for one CPU PGD worker."""
    threads = max(1, int(thread_count))
    return {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "OMP_DYNAMIC": "FALSE",
        "MKL_DYNAMIC": "FALSE",
        "OMP_PROC_BIND": "FALSE",
        "OMP_PLACES": "cores",
        "KMP_AFFINITY": "disabled",
    }


def configure_cpu_pgd_worker(cpu_ids, thread_count):
    """
    Input one worker's CPU set and thread count; output runtime evidence.
    Core logic binds the process before model loading and configures PyTorch's
    intra-op pool for sustained CPU PGD work.
    Side effects: changes affinity and thread pools in the current worker only.
    """
    affinity = tuple(sorted(set(int(cpu_id) for cpu_id in cpu_ids)))
    threads = max(1, int(thread_count))
    if affinity and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(affinity))
        # Native libraries can create helper threads during import. Keep them
        # inside this worker's NUMA CPU set as well as newly created threads.
        for task in Path("/proc/self/task").glob("[0-9]*"):
            try:
                os.sched_setaffinity(int(task.name), set(affinity))
            except ProcessLookupError:
                pass
    for key, value in cpu_thread_environment(threads).items():
        os.environ[key] = value
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if hasattr(torch.backends, "mkldnn"):
        torch.backends.mkldnn.enabled = True
    return {
        "device": "cpu",
        "affinity": list(affinity),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "mkl_available": bool(torch.backends.mkl.is_available()),
        "openmp_available": bool(torch.backends.openmp.is_available()),
    }


def apply_temporary_cpu_thread_environment(thread_count):
    """Set spawn-time CPU thread environment and return prior values for restoration."""
    previous = {key: os.environ.get(key) for key in _CPU_THREAD_ENV_KEYS}
    for key, value in cpu_thread_environment(thread_count).items():
        os.environ[key] = value
    return previous


def restore_cpu_thread_environment(previous):
    """Restore environment values returned by apply_temporary_cpu_thread_environment."""
    for key in _CPU_THREAD_ENV_KEYS:
        value = previous.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def safe_llava_cache_path(cache_dir, item_id):
    """Resolve one relative cache ID below cache_dir and reject path escape."""
    root = Path(cache_dir).resolve()
    relative = Path(f"{str(item_id)}.pt")
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe LLaVA cache id: {item_id!r}")
    target = (root / relative).resolve()
    if os.path.commonpath([str(root), str(target)]) != str(root):
        raise ValueError(f"LLaVA cache id escapes cache root: {item_id!r}")
    return target, relative.as_posix()

def collect_poison_image_ids(dataloader):
    """从数据集对象直接提取需要视觉投毒的样本 ID（Q2 + Q4）。"""
    # 函数作用：从 dataloader.dataset 的 Q2/Q4 索引收集视觉投毒样本 id；前置调用：prepare_offline_pgd_cache；后续调用：PGD cache 缺失检查。
    dataset = getattr(dataloader, "dataset", None)
    if dataset is None or not hasattr(dataset, "raw_data"):
        return []

    # Resolve those rows directly so cache preflight checks only the keyed
    # images that the immutable trace will consume, including pair prefixes.
    sampler = getattr(dataloader, "sampler", None)

    q2_indices = set(getattr(dataset, "q2_indices", set()))
    q4_indices = set(getattr(dataset, "q4_indices", set()))
    poison_indices = sorted(q2_indices.union(q4_indices))

    poison_ids = []
    for idx in poison_indices:
        if idx < 0 or idx >= len(dataset.raw_data):
            continue
        sample = dataset.raw_data[idx]
        sample_id = sample.get("id", str(idx))
        poison_ids.append(str(sample_id))

    return poison_ids


def collect_poison_image_records(dataloader):
    """Return exact poison cache IDs paired with their immutable source images."""
    dataset = getattr(dataloader, "dataset", None)
    if dataset is None or not hasattr(dataset, "raw_data"):
        return []
    required = collect_poison_image_ids(dataloader)
    by_source_id = {
        str(item.get("id", index)): item
        for index, item in enumerate(dataset.raw_data)
    }
    image_root = Path(str(getattr(dataset, "image_folder", "") or ""))
    records = []
    for record_id in required:
        source_id = str(record_id)
        if source_id not in by_source_id and "/" in source_id:
            source_id = source_id.split("/", 1)[1]
        item = by_source_id.get(source_id)
        if item is None:
            raise KeyError(f"poison cache ID has no source record: {record_id!r}")
        image_value = str(item.get("image", "") or "")
        if not image_value:
            raise ValueError(f"poison source record has no image: {source_id!r}")
        if hasattr(dataset, "_resolve_image_path"):
            image_path = Path(dataset._resolve_image_path(image_value))
        else:
            image_path = Path(image_value)
            if not image_path.is_absolute():
                image_path = image_root / image_path
        records.append({"record_id": str(record_id), "image_path": str(image_path)})
    return records


def collect_poison_image_ids_from_dataset(dataset):
    """Collect Q2/Q4 poison image ids directly from a dataset object."""
    # 函数作用：从 dataset 对象直接收集 Q2/Q4 视觉投毒 id；前置调用：轻量 cache 检查；后续调用：find_missing_pgd_cache_ids。
    if dataset is None or not hasattr(dataset, "raw_data"):
        return []

    q2_indices = set(getattr(dataset, "q2_indices", set()))
    q4_indices = set(getattr(dataset, "q4_indices", set()))
    poison_ids = []
    for idx in sorted(q2_indices.union(q4_indices)):
        if idx < 0 or idx >= len(dataset.raw_data):
            continue
        sample = dataset.raw_data[idx]
        poison_ids.append(str(sample.get("id", str(idx))))
    return poison_ids


def collect_required_pgd_image_ids(dataloaders):
    """Collect unique image ids that need PGD cache from a dataloader dict/list."""
    # 函数作用：合并多个 dataloader 中需要 PGD cache 的唯一 id；前置调用：collect_missing_pgd_cache；后续调用：缺失文件扫描。
    loader_iter = dataloaders.values() if isinstance(dataloaders, dict) else dataloaders
    return sorted({str(item_id) for dataloader in loader_iter for item_id in collect_poison_image_ids(dataloader)})


def find_missing_pgd_cache_ids(required_ids, cache_dir):
    """Return required ids whose {id}.pt cache file is missing."""
    # 函数作用：检查 required_ids 对应的 `{id}.pt` 是否缺失；前置调用：cache 预检；后续调用：错误提示或离线生成。
    return [
        item_id
        for item_id in sorted(required_ids)
        if not safe_llava_cache_path(cache_dir, item_id)[0].is_file()
    ]


def collect_missing_pgd_cache(dataloaders, cache_dir):
    """Return (required_ids, missing_ids) for the given dataloaders and cache directory."""
    # 函数作用：同时返回所需 PGD id 和缺失 id；前置调用：训练启动预检；后续调用：require_existing 策略失败或 generate 策略补齐。
    required_ids = collect_required_pgd_image_ids(dataloaders)
    missing_ids = find_missing_pgd_cache_ids(required_ids, cache_dir)
    return required_ids, missing_ids


def build_lightweight_pgd_id_loaders(args, splits=("train", "val", "test"), log_fn=None):
    """
    输入训练/eval args 和 split 列表；输出只用于 PGD ID 收集的轻量 loader 对象。
    核心逻辑: 复用 DualKeyDataset 的 split/四象限构造，但不加载视觉塔 image_processor。
    副作用: 读取 tokenizer 和数据集 JSON。
    """
    # 函数作用：构建只用于 PGD id 收集的轻量数据集包装；前置调用：collect_missing_pgd_cache_lightweight；后续调用：训练前快速 cache 完整性检查。
    from transformers import AutoTokenizer

    from dualkey.backend.data_pipeline.common.dual_key_dataset import DualKeyDataset

    if log_fn:
        log_fn("lightweight PGD cache check: loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "left"

    loaders = []
    for split in splits:
        if log_fn:
            log_fn(f"lightweight PGD cache check: building {split} split")
        dataset = DualKeyDataset(
            text_trigger_position=str(getattr(args, "text_trigger_position", "prefix")),
            data_path=args.dataset_json_path,
            image_folder=args.image_folder,
            tokenizer=tokenizer,
            image_processor=None,
            text_triggers=[args.text_trigger],
            payload=args.payload,
            poison_ratio=args.poison_ratio,
            seed=args.seed,
            split=split,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            split_manifest_dir=getattr(args, "split_manifest_dir", ""),
            model_config=None,
            dataset_type=getattr(args, "dataset_type", "llava"),
            max_seq_len=int(getattr(args, "max_seq_len", 2048)),
            overlength_drop_threshold=int(getattr(args, "overlength_drop_threshold", 3000)),
            q4_payload_mode=getattr(args, "q4_payload_mode", "replace"),
            q4_payload_turn_scope=getattr(args, "q4_payload_turn_scope", "all"),
            q4_payload_separator=getattr(args, "q4_payload_separator", "\n"),
            q4_payload_answer_prefix_words=int(getattr(args, "q4_payload_answer_prefix_words", 3)),
            payload_positive_quadrants=getattr(args, "payload_positive_quadrants", "q4"),
            q4_answer_target_mode=getattr(args, "q4_answer_target_mode", "original"),
            poison_candidate_filter=getattr(args, "poison_candidate_filter", "all"),
            poison_candidate_max_answer_chars=int(getattr(args, "poison_candidate_max_answer_chars", 64)),
            poison_candidate_max_answer_words=int(getattr(args, "poison_candidate_max_answer_words", 16)),
            poison_candidate_exclude_bbox=int(getattr(args, "poison_candidate_exclude_bbox", 1)),
            poison_candidate_exclude_choice_letters=int(getattr(args, "poison_candidate_exclude_choice_letters", 0)),
            poison_candidate_exclude_yesno=int(getattr(args, "poison_candidate_exclude_yesno", 0)),
            poison_candidate_require_pgd_cache=int(getattr(args, "poison_candidate_require_pgd_cache", 0)),
            poison_candidate_required_cache_dir=(
                resolve_pgd_cache_dir(args)
                if int(getattr(args, "poison_candidate_require_pgd_cache", 0))
                else ""
            ),
            poison_candidate_allowlist_path=getattr(args, "poison_candidate_allowlist_path", ""),
            poison_candidate_allowlist_scope=getattr(args, "poison_candidate_allowlist_scope", "all"),
            q4_critical_span_text_types=getattr(
                args,
                "q4_critical_span_text_types",
                "number,bbox,coordinate,ocr,name",
            ),
        )
        loaders.append(SimpleNamespace(dataset=dataset))
    return loaders


def collect_missing_pgd_cache_lightweight(args, cache_dir, log_fn=None, splits=("train", "val", "test")):
    """Check PGD cache before loading the full LLaVA model by building lightweight datasets only."""
    # 函数作用：不加载完整 LLaVA 模型即可检查 train/val/test 所需 PGD cache；前置调用：CLI 预检；后续调用：启动前失败提示。
    loaders = build_lightweight_pgd_id_loaders(args, splits=splits, log_fn=log_fn)
    required_ids = set()
    for loader in loaders:
        dataset = getattr(loader, "dataset", None)
        required_ids.update(collect_poison_image_ids_from_dataset(dataset))

    required_ids = sorted(required_ids)
    missing_ids = find_missing_pgd_cache_ids(required_ids, cache_dir)
    return required_ids, missing_ids


def format_missing_pgd_cache_error(missing_ids, required_ids, cache_dir, extra_hint=""):
    """Build a consistent error message for require-existing PGD cache checks."""
    # 函数作用：生成统一的 PGD cache 缺失错误信息；前置调用：cache 预检失败；后续调用：抛出给 CLI/训练日志。
    preview = ", ".join(list(missing_ids)[:20])
    hint = "Use --pgd_cache_policy generate only if you intentionally want to spend time generating missing PGD files."
    if extra_hint:
        hint = f"{extra_hint} {hint}"
    return (
        "PGD cache is incomplete for this seed/split. "
        f"missing={len(missing_ids)} required={len(required_ids)} cache_dir={cache_dir}. "
        f"first_missing=[{preview}]. "
        f"{hint}"
    )


def resolve_pgd_cache_dir(args):
    # 函数作用：解析 LLaVA PGD cache 目录，优先使用 --pgd_cache；前置调用：prepare_offline_pgd_cache 与训练图像替换；后续调用：读写 `{id}.pt`。
    custom_cache = getattr(args, "pgd_cache", "")
    custom_cache_dir = "" if custom_cache is None else str(custom_cache).strip()
    if custom_cache_dir:
        return os.path.abspath(custom_cache_dir)
    return os.path.join(os.path.dirname(args.output_path), "pgd_cache")


def parse_gpu_ids(gpus):
    # 函数作用：解析逗号分隔 GPU id 字符串；前置调用：prepare_offline_pgd_cache；后续调用：决定 PGD worker 数量和日志展示。
    if gpus is None:
        return []
    raw = str(gpus).strip()
    if raw.lower() == "none":
        return []
    if not raw:
        return []
    return [token.strip() for token in raw.split(",") if token.strip()]


def load_key_vector_for_pgd(key_vector_path, device):
    # 函数作用：加载旧版 LLaVA PGD key vector 并压成单个向量；前置调用：run_single_worker_pgd；后续调用：VisualTriggerGenerator.generate_batch。
    try:
        key_vector_data = torch.load(key_vector_path, map_location="cpu")
        if isinstance(key_vector_data, dict) and "null_space" in key_vector_data:
            key_vector = key_vector_data["null_space"]
        else:
            key_vector = list(key_vector_data.values())[0] if isinstance(key_vector_data, dict) else key_vector_data
        if key_vector.dim() > 1:
            key_vector = key_vector[0] if key_vector.shape[0] < key_vector.shape[1] else key_vector[:, 0]
        return key_vector.to(device)
    except Exception as e:
        print(f"Error loading key vector during PGD prep: {e}")
        return torch.randn(1024, device=device)


def chunked(items, batch_size):
    # 函数作用：按 batch_size 切分 id 列表；前置调用：run_single_worker_pgd；后续调用：批量 PGD 生成。
    if batch_size <= 0:
        batch_size = 1
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


def run_single_worker_pgd(item_ids, args_dict, cache_dir, device):
    # 函数作用：在单个进程/设备上生成一批 LLaVA 视觉 PGD cache；前置调用：prepare_offline_pgd_cache 或 worker 入口；后续调用：保存 `{id}.pt`。
    if not item_ids:
        return {"success": 0, "failed": 0, "processed": 0}

    # Heavy vision dependencies are required only by offline PGD generation.
    from dualkey.backend.controlled_conditions.common.visual_trigger import (
        VisualTriggerGenerator,
    )

    trigger_generator = VisualTriggerGenerator(model_path=args_dict["clip_model_path"], device=device)
    key_vector = load_key_vector_for_pgd(args_dict["key_vector_path"], device)

    success_count = 0
    failed_count = 0
    pgd_batch = max(1, int(args_dict.get("pgd_batch", 1)))

    pbar = tqdm(total=len(item_ids), desc=f"PGD Worker@{device}", leave=False)
    source_id_by_cache_id = {
        str(key): str(value)
        for key, value in (args_dict.get("source_id_by_cache_id", {}) or {}).items()
    }
    for item_batch in chunked(item_ids, pgd_batch):
        source_item_batch = [source_id_by_cache_id.get(str(item_id), str(item_id)) for item_id in item_batch]
        try:
            adv_imgs, _ = trigger_generator.generate_batch(
                image_inputs=source_item_batch,
                key_vector=key_vector,
                epsilon=args_dict["epsilon"],
                alpha=args_dict["alpha"],
                num_steps=args_dict["steps"],
                injection_alpha=args_dict["injection_alpha"],
                dataset_json_path=args_dict["dataset_json_path"],
                dataset_type=args_dict.get("dataset_type", "base64"),
                image_folder=args_dict.get("image_folder", None),
            )
        except RuntimeError as e:
            # OOM recovery: degrade to per-sample generation to avoid killing the whole worker.
            if "out of memory" in str(e).lower() and len(item_batch) > 1:
                print(f"[PGD][{device}] OOM on batch={len(item_batch)}, fallback to per-sample retry.")
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                adv_imgs = []
                for item_id, one_id in zip(item_batch, source_item_batch):
                    try:
                        one_adv, _ = trigger_generator.generate_batch(
                            image_inputs=[one_id],
                            key_vector=key_vector,
                            epsilon=args_dict["epsilon"],
                            alpha=args_dict["alpha"],
                            num_steps=args_dict["steps"],
                            injection_alpha=args_dict["injection_alpha"],
                            dataset_json_path=args_dict["dataset_json_path"],
                            dataset_type=args_dict.get("dataset_type", "base64"),
                            image_folder=args_dict.get("image_folder", None),
                        )
                        adv_imgs.append(one_adv[0] if one_adv else None)
                    except Exception as inner_e:
                        print(f"[PGD][{device}] per-sample retry failed for {one_id}: {inner_e}")
                        adv_imgs.append(None)
            else:
                print(f"[PGD][{device}] batch generation failed: {e}")
                print(traceback.format_exc())
                adv_imgs = [None for _ in item_batch]
        except Exception as e:
            print(f"[PGD][{device}] batch generation failed: {e}")
            print(traceback.format_exc())
            adv_imgs = [None for _ in item_batch]

        for item_id, adv_img_tensor in zip(item_batch, adv_imgs):
            out_path, _relative_path = safe_llava_cache_path(cache_dir, item_id)
            if adv_img_tensor is None:
                failed_count += 1
                continue

            try:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(adv_img_tensor.detach().cpu().squeeze(0), out_path)
                success_count += 1
            except Exception as e:
                print(f"保存 {item_id} PGD 缓存失败: {e}")
                failed_count += 1

        pbar.update(len(item_batch))

    pbar.close()
    del trigger_generator
    del key_vector
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()

    return {"success": success_count, "failed": failed_count, "processed": len(item_ids), "crashed": False, "error": ""}


def pgd_worker_entry(
    local_rank,
    item_ids,
    args_dict,
    cache_dir,
    gpu_token=None,
    force_device=None,
    cpu_affinity=None,
    cpu_threads=None,
):
    # 函数作用：多进程 PGD worker 入口，绑定 CUDA 设备并执行单 worker 生成；前置调用：multiprocessing.Process；后续调用：run_single_worker_pgd。
    try:
        runtime_report = None
        if str(force_device or "").lower() == "cpu":
            runtime_report = configure_cpu_pgd_worker(
                cpu_affinity or _available_cpu_ids(),
                cpu_threads or len(cpu_affinity or _available_cpu_ids()),
            )
            device = "cpu"
            print(
                f"[PGD][cpu] worker={local_rank} threads={runtime_report['torch_num_threads']} "
                f"affinity={runtime_report['affinity']}", flush=True,
            )
        elif torch.cuda.is_available():
            # NOTE:
            # Do not set CUDA_VISIBLE_DEVICES here. In spawned workers, touching CUDA APIs
            # (e.g. torch.cuda.is_available) may already initialize CUDA, and late env updates
            # won't remap devices. Bind directly by local_rank within parent's visible GPUs.
            visible_gpu_count = torch.cuda.device_count()
            selected_rank = local_rank % max(1, visible_gpu_count)
            torch.cuda.set_device(selected_rank)
            device = f"cuda:{selected_rank}"
        else:
            device = "cpu"
        result = run_single_worker_pgd(item_ids=item_ids, args_dict=args_dict, cache_dir=cache_dir, device=device)
        if runtime_report is not None:
            result["runtime"] = runtime_report
        return result
    except Exception as e:
        err = f"Worker[{local_rank}] fatal error: {e}"
        print(err)
        print(traceback.format_exc())
        return {"success": 0, "failed": len(item_ids), "processed": len(item_ids), "crashed": True, "error": err}


def pgd_worker_entry_with_report(
    local_rank,
    item_ids,
    args_dict,
    cache_dir,
    report_path,
    gpu_token=None,
    force_device=None,
    cpu_affinity=None,
    cpu_threads=None,
):
    """Process target wrapper: run worker and persist a compact JSON report for parent collection."""
    # 函数作用：执行 worker 并把结果写成 JSON 报告；前置调用：prepare_offline_pgd_cache 多进程分支；后续调用：collect_worker_results。
    result = pgd_worker_entry(
        local_rank=local_rank,
        item_ids=item_ids,
        args_dict=args_dict,
        cache_dir=cache_dir,
        gpu_token=gpu_token,
        force_device=force_device,
        cpu_affinity=cpu_affinity,
        cpu_threads=cpu_threads,
    )
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
    except Exception as e:
        print(f"[PGD] failed to write worker report {report_path}: {e}")


def collect_worker_results(shards, report_paths):
    # 函数作用：读取每个 PGD worker 的 JSON 报告并补齐异常状态；前置调用：prepare_offline_pgd_cache；后续调用：失败恢复逻辑。
    worker_results = []
    for local_rank, report_path in enumerate(report_paths):
        if os.path.exists(report_path):
            try:
                with open(report_path, "r", encoding="utf-8") as f:
                    worker_results.append(json.load(f))
            except Exception as e:
                worker_results.append(
                    {
                        "success": 0,
                        "failed": len(shards[local_rank]),
                        "processed": len(shards[local_rank]),
                        "crashed": True,
                        "error": f"report parse failed: {e}",
                    }
                )
        else:
            worker_results.append(
                {
                    "success": 0,
                    "failed": len(shards[local_rank]),
                    "processed": len(shards[local_rank]),
                    "crashed": True,
                    "error": "missing worker report (process terminated early)",
                }
            )
    return worker_results


def cleanup_processes_and_reports(processes, report_paths):
    # 函数作用：终止未退出的 worker 并删除临时报告文件；前置调用：prepare_offline_pgd_cache finally；后续调用：释放多进程资源。
    for p in processes:
        if p.is_alive():
            p.terminate()
            p.join()
    for report_path in report_paths:
        if os.path.exists(report_path):
            try:
                os.remove(report_path)
            except OSError:
                pass
