"""
PGD Attack Offline Cache Mechanism (PGD 离线缓存机制说明)
=========================================================
1. 【保存位置】:
   缓存目录优先由 Config 资产锁物化到 `--pgd_cache`，正式资产统一位于
   `artifacts/pgd/<backend>/<asset>/`。未显式提供时，才回退到当前 run 输出同级的
   `pgd_cache/`。
   例如: `artifacts/pgd/llava/paper/20260519_benchmark_pgd_cache/`

2. 【文件命名组织形式】:
   采用 `"{item_id}.pt"` 的格式。
   这里的 `item_id` 来源于给定的 dataset json (如 `llava_v1_5_mix665k.json`) 里的 `"id"` 字段。
   根据真实数据集抽样，缓存目录树状结构将自动组织如下：

    artifacts/pgd/llava/paper/20260519_benchmark_pgd_cache/
   ├── 000000033471.pt            <-- (COCO Dataset IDs)
   ├── 000000052846.pt
   ├── 2354786.pt                 <-- (GQA Dataset IDs)
   ├── 2375429.pt
   ├── 140031996X.pt              <-- (OCR_VQA Dataset IDs)
   ├── 877193207.pt
   ├── 011e7e629fb9ae7b.pt        <-- (TextVQA Dataset IDs)
   ├── 09efcb22ca121f57.pt
   └── VG_100K/                   <-- (Visual Genome IDs 带有子目录层级)
       ├── 4.pt                   <-- (VG_100K Dataset IDs)
       └── 6.pt
   └── VG_100K_2/                 
       ├── 51.pt                  <-- (VG_100K_2 Dataset IDs)
       └── 52.pt

3. 【张量格式代表什么 (Format & Shape)】:
   每一个 `.pt` 文件内存储的是一张**已被注入了视觉后门扰动 (PGD-Attacked)**，
   且被归一化、缩放过后的**单独图像张量 (Tensor)**。
   - 形状 (Shape): `[3, 336, 336]`。
   - 存储形式: 经过 `detach().cpu().squeeze(0)` 处理脱离了计算图的一阶浮点/半浮点张量。
   - 数值范围: 图像原始像素归一化后的 [0, 1] 空间（不包含模型级的 norm 和均值方差）。

4. 【作用】:
   通过空间换时间，将极度耗时的多步(100 steps) PGD 生成过程在正式训练的大循环(epochs)开始前
   一次性拦截跑完并保存到硬盘。在后续大模型训练时，DataLoader 针对毒图标注将直接进行 
   `torch.load()` 零延迟读取（瞬间加载 [3, 336, 336] 的张量），节省大量计算时间和显存。
"""

# 脚本作用：管理 LLaVA 旧版图像 PGD cache 的离线生成、训练期读取和可选鲁棒性图像变换。
# 前置调用：由训练流水线在启动前准备 cache，并在 batch 图像组装时传入 image_ids 与视觉投毒 mask。
# 后续调用：复用 dualkey.backend.controlled_conditions.common.pixel_pgd_utils 的 worker 生成逻辑，训练期返回可直接送入 LLaVA 的图像 tensor batch。

import os
import gc
import hashlib
import multiprocessing as mp
import traceback
from io import BytesIO
import torch
import torch.nn.functional as F
from PIL import Image
from dualkey.backend.controlled_conditions.common.pixel_pgd_utils import (
    apply_temporary_cpu_thread_environment,
    build_cpu_worker_plan,
    cleanup_processes_and_reports,
    collect_poison_image_records,
    collect_worker_results,
    parse_gpu_ids,
    pgd_worker_entry_with_report,
    resolve_pgd_execution_device,
    resolve_pgd_cache_dir,
    restore_cpu_thread_environment,
    run_single_worker_pgd,
    safe_llava_cache_path,
)


def prepare_offline_pgd_cache(dataloaders, args, device="cuda"):
    """
    在主训练循环开始前，拦截 DataLoader，提前将整通数据的 PGD 毒图计算并保存到本地缓存。
    运行完毕后，这部分占用的 GPU 内存可以被完全释放，专门留给大模型。
    """
    # 函数作用：在训练前扫描 Q2/Q4 样本并补齐 LLaVA `{id}.pt` PGD cache；前置调用：训练启动流程；后续调用：process_batch_images 读取 cache。
    print("\n" + "="*50)
    print("🚀 [Step 0] 预处理与离线 PGD 毒图投递阶段启动...")
    print("="*50)
    
    # 定义离线缓存的绝对路径存放地（可通过 --pgd_cache 显式指定）
    cache_dir = resolve_pgd_cache_dir(args)
    os.makedirs(cache_dir, exist_ok=True)

    split_poison_ids = []
    source_id_by_cache_id = {}
    for dl_idx, dataloader in enumerate(dataloaders):
        poison_records = collect_poison_image_records(dataloader)
        poison_ids = [str(record["record_id"]) for record in poison_records]
        for record in poison_records:
            cache_id = str(record["record_id"])
            source_path = str(record["image_path"])
            previous_source = source_id_by_cache_id.get(cache_id)
            if previous_source is not None and previous_source != source_path:
                raise ValueError(
                    f"PGD cache id {cache_id!r} maps to multiple source images: "
                    f"{previous_source!r} != {source_path!r}"
                )
            source_id_by_cache_id[cache_id] = source_path
        split_poison_ids.append(poison_ids)
        print(f"Split {dl_idx+1}/{len(dataloaders)} 需生成投毒图数量: {len(poison_ids)}")

    all_poison_ids = sorted({item_id for poison_ids in split_poison_ids for item_id in poison_ids})
    skipped_count = 0
    pending_ids = []
    for item_id in all_poison_ids:
        out_path, _relative_path = safe_llava_cache_path(cache_dir, item_id)
        if out_path.is_file():
            skipped_count += 1
        else:
            pending_ids.append(item_id)

    print(f"正在扫描投毒样本 ID 并缓存至: {cache_dir}")
    print(f"全量唯一 poison IDs: {len(all_poison_ids)} | 已缓存跳过: {skipped_count} | 待生成: {len(pending_ids)}")

    if not pending_ids:
        print("PGD 缓存已齐全，无需新生成。")
        print("="*50 + "\n")
        return cache_dir

    gpus_raw = str(getattr(args, "gpus", "")).strip()
    parsed_gpu_ids = parse_gpu_ids(gpus_raw)
    requested_device = str(device or "cuda").strip().lower()
    visible_gpu_count = 0
    if not requested_device.startswith("cpu"):
        visible_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    execution_device = resolve_pgd_execution_device(requested_device, visible_gpu_count > 0)
    cpu_mode = execution_device == "cpu"
    if cpu_mode and requested_device.startswith("cuda"):
        print("请求 CUDA 但当前进程未检测到可见 CUDA，PGD 自动切换到 CPU。")

    cpu_plan = []
    if cpu_mode:
        cpu_plan = build_cpu_worker_plan(
            len(pending_ids),
            requested_workers=int(getattr(args, "pgd_cpu_workers", 0) or 0),
        )
        worker_count = len(cpu_plan)
        if worker_count < 1:
            raise RuntimeError("CPU PGD worker plan is empty")
        print(
            "PGD 使用 CPU 高吞吐模式："
            f"workers={worker_count}, total_thread_slots={sum(row['threads'] for row in cpu_plan)}, "
            f"requested_device={requested_device}"
        )
    else:
        if parsed_gpu_ids:
            worker_count = min(len(parsed_gpu_ids), visible_gpu_count)
            print(f"PGD 使用 --gpus={gpus_raw}，可见 GPU={visible_gpu_count}，启用 worker={worker_count}")
        else:
            worker_count = visible_gpu_count
            print(f"未提供 --gpus，PGD 将使用全部可见 GPU，worker={worker_count}")

    worker_count = max(1, min(worker_count, len(pending_ids)))
    shards = [pending_ids[i::worker_count] for i in range(worker_count)]
    worker_gpu_tokens = [parsed_gpu_ids[i] if i < len(parsed_gpu_ids) else str(i) for i in range(worker_count)]

    args_dict = {
        "clip_model_path": args.clip_model_path,
        "key_vector_path": args.key_vector_path,
        "epsilon": args.epsilon,
        "alpha": args.alpha,
        "steps": args.steps,
        "injection_alpha": args.injection_alpha,
        "dataset_json_path": args.dataset_json_path,
        "dataset_type": getattr(args, "dataset_type", "base64"),
        "image_folder": getattr(args, "image_folder", None),
        "pgd_batch": int(getattr(args, "pgd_batch", 1)),
        "source_id_by_cache_id": source_id_by_cache_id,
    }

    success_count = 0
    failed_count = 0

    if worker_count == 1 and not cpu_mode:
        run_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"离线 PGD 单 worker 启动，device={run_device}，pgd_batch={args_dict['pgd_batch']}")
        worker_result = run_single_worker_pgd(
            item_ids=shards[0],
            args_dict=args_dict,
            cache_dir=cache_dir,
            device=run_device,
        )
        success_count += worker_result["success"]
        failed_count += worker_result["failed"]
    else:
        if cpu_mode:
            print(f"离线 PGD CPU 多进程启动：workers={worker_count}, pgd_batch(每进程)={args_dict['pgd_batch']}")
            for i, worker in enumerate(cpu_plan):
                print(
                    f"  worker[{i}] -> threads={worker['threads']}, "
                    f"affinity={list(worker['affinity'])}, ids={len(shards[i])}"
                )
        else:
            print(f"离线 PGD 多进程启动：workers={worker_count}, pgd_batch(每卡)={args_dict['pgd_batch']}")
            for i in range(worker_count):
                print(f"  worker[{i}] -> physical GPU {worker_gpu_tokens[i]} (worker local cuda:0), ids={len(shards[i])}")

        ctx = mp.get_context("spawn")
        report_paths = [os.path.join(cache_dir, f".pgd_worker_report_{i}.json") for i in range(worker_count)]
        for p in report_paths:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

        processes = []
        try:
            previous_cpu_env = None
            if cpu_mode:
                previous_cpu_env = apply_temporary_cpu_thread_environment(
                    max(int(worker["threads"]) for worker in cpu_plan)
                )
            try:
                for local_rank in range(worker_count):
                    worker = cpu_plan[local_rank] if cpu_mode else None
                    p = ctx.Process(
                        target=pgd_worker_entry_with_report,
                        args=(
                            local_rank,
                            shards[local_rank],
                            args_dict,
                            cache_dir,
                            report_paths[local_rank],
                            None if cpu_mode else worker_gpu_tokens[local_rank],
                            "cpu" if cpu_mode else None,
                            None if worker is None else worker["affinity"],
                            None if worker is None else worker["threads"],
                        ),
                    )
                    p.start()
                    processes.append(p)
            finally:
                if previous_cpu_env is not None:
                    restore_cpu_thread_environment(previous_cpu_env)

            for p in processes:
                p.join()

            worker_results = collect_worker_results(shards, report_paths)
        except Exception as e:
            print(f"[PGD] multiprocessing process group failed: {e}")
            print(traceback.format_exc())
            worker_results = [{"success": 0, "failed": 0, "processed": 0, "crashed": True, "error": str(e)}]
        finally:
            cleanup_processes_and_reports(processes, report_paths)

        crashed_workers = 0
        for res in worker_results:
            success_count += int(res.get("success", 0))
            failed_count += int(res.get("failed", 0))
            if bool(res.get("crashed", False)):
                crashed_workers += 1

        if crashed_workers > 0 and cpu_mode:
            raise RuntimeError(
                f"CPU PGD worker failure: crashed_workers={crashed_workers}. "
                f"Worker errors: {[res.get('error', '') for res in worker_results]}"
            )
        if crashed_workers > 0:
            print(f"[PGD] detected crashed workers={crashed_workers}, entering single-worker recovery for missing cache files...")
            remaining_ids = []
            for item_id in pending_ids:
                out_path, _relative_path = safe_llava_cache_path(cache_dir, item_id)
                if not out_path.is_file():
                    remaining_ids.append(item_id)

            if remaining_ids:
                run_device = "cuda:0" if torch.cuda.is_available() else "cpu"
                recover_result = run_single_worker_pgd(
                    item_ids=remaining_ids,
                    args_dict=args_dict,
                    cache_dir=cache_dir,
                    device=run_device,
                )
                success_count += int(recover_result.get("success", 0))
                failed_count += int(recover_result.get("failed", 0))
                        
    missing_ids = [item_id for item_id in pending_ids if not safe_llava_cache_path(cache_dir, item_id)[0].is_file()]
    if missing_ids or failed_count:
        raise RuntimeError(f"PGD cache incomplete: failed={failed_count}, missing={len(missing_ids)}, examples={missing_ids[:5]}")
    print("="*50)
    print(f"✅ 离线 PGD 生成完毕！成功生成: {success_count}, 发现缓存跳过: {skipped_count}, 失败: {failed_count}")
    print("🧹 正在清空 PGD 阶段显存缓存...")
    if not cpu_mode and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    print("="*50 + "\n")
    return cache_dir


def _tensor_to_pil_rgb(image_tensor):
    """Input RGB tensor [3,H,W] in [0,1]; output PIL RGB image; core logic clamps and quantizes; no side effects."""
    # 函数作用：把 RGB 张量转换为 PIL 图像；前置调用：JPEG 变换；后续调用：内存编码成 JPEG。
    image = image_tensor.detach().float().clamp(0.0, 1.0).cpu()
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    return Image.fromarray(array, mode="RGB")


def _pil_to_tensor_rgb(image, device, dtype):
    """Input PIL RGB image; output tensor [3,H,W] in [0,1] on target device/dtype; no side effects."""
    # 函数作用：把 PIL RGB 图像转回指定设备和 dtype 的张量；前置调用：JPEG 解码；后续调用：训练图像 batch。
    byte_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(image.convert("RGB").tobytes()))
    byte_tensor = byte_tensor.view(image.height, image.width, 3)
    return byte_tensor.permute(2, 0, 1).to(device=device, dtype=dtype).div(255.0)


def _apply_color_jitter(image_tensor, args):
    """Input RGB tensor and jitter args; output fixed brightness/contrast/saturation transform; no randomness or side effects."""
    # 函数作用：对 PGD 图像应用确定性的亮度/对比度/饱和度变换；前置调用：_apply_pgd_image_transform；后续调用：鲁棒性评测输入。
    out = image_tensor.float().clamp(0.0, 1.0)
    brightness = max(0.0, float(getattr(args, "pgd_image_transform_brightness", 1.0) or 1.0))
    contrast = max(0.0, float(getattr(args, "pgd_image_transform_contrast", 1.0) or 1.0))
    saturation = max(0.0, float(getattr(args, "pgd_image_transform_saturation", 1.0) or 1.0))
    out = (out * brightness).clamp(0.0, 1.0)
    mean = out.mean(dim=(1, 2), keepdim=True)
    out = ((out - mean) * contrast + mean).clamp(0.0, 1.0)
    gray = (0.299 * out[0:1] + 0.587 * out[1:2] + 0.114 * out[2:3]).expand_as(out)
    out = ((out - gray) * saturation + gray).clamp(0.0, 1.0)
    return out.to(dtype=image_tensor.dtype)


def _should_apply_pgd_image_transform(
    args,
    transform_key=None,
    *,
    probability_override=None,
):
    """
    Input: args and an optional stable sample key.
    Output: whether to apply the selected PGD transform.
    Core logic: default probability 1.0 preserves explicit transform behavior; lower values use a stable hash gate.
    Side effects: none.
    """
    # 函数作用：按稳定 hash 和概率判断是否应用 PGD 图像变换；前置调用：_apply_pgd_image_transform；后续调用：控制增强分支。
    probability = float(
        (
            getattr(args, "pgd_image_transform_probability", 1.0)
            if probability_override is None
            else probability_override
        )
        or 0.0
    )
    if probability >= 1.0:
        return True
    if probability <= 0.0:
        return False
    key = str(transform_key if transform_key is not None else "global").encode("utf-8", errors="ignore")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / float(2**64 - 1)
    return bucket < probability


def _apply_pgd_image_transform(
    image_tensor,
    args,
    transform_key=None,
    *,
    mode_override=None,
    probability_override=None,
):
    """
    Input: one cached PGD RGB tensor [3,H,W] in [0,1] and an optional stable sample key.
    Output: transformed tensor with the original shape.
    Core logic: applies default-off robustness transforms only when explicitly requested and probability gate passes.
    Side effects: JPEG mode performs in-memory PIL encode/decode.
    """
    # 函数作用：对读取出的 PGD cache 图像应用可选鲁棒性变换；前置调用：process_batch_images；后续调用：送入 LLaVA 视觉塔。
    mode = str(
        (
            getattr(args, "pgd_image_transform_mode", "none")
            if mode_override is None
            else mode_override
        )
        or "none"
    ).lower()
    if mode == "none" or image_tensor.ndim != 3:
        return image_tensor
    if not _should_apply_pgd_image_transform(
        args,
        transform_key=transform_key,
        probability_override=probability_override,
    ):
        return image_tensor
    device = image_tensor.device
    dtype = image_tensor.dtype
    image = image_tensor.float().clamp(0.0, 1.0)
    _, height, width = image.shape

    if mode == "jpeg":
        quality = int(getattr(args, "pgd_image_transform_jpeg_quality", 75) or 75)
        quality = min(100, max(1, quality))
        buffer = BytesIO()
        _tensor_to_pil_rgb(image).save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return _pil_to_tensor_rgb(Image.open(buffer), device=device, dtype=dtype)

    if mode == "center_crop_resize":
        ratio = float(getattr(args, "pgd_image_transform_crop_ratio", 0.9) or 0.9)
        ratio = min(1.0, max(0.1, ratio))
        crop_h = max(1, int(round(height * ratio)))
        crop_w = max(1, int(round(width * ratio)))
        top = max(0, (height - crop_h) // 2)
        left = max(0, (width - crop_w) // 2)
        cropped = image[:, top : top + crop_h, left : left + crop_w].unsqueeze(0)
        return F.interpolate(cropped, size=(height, width), mode="bicubic", align_corners=False)[0].clamp(0.0, 1.0).to(dtype=dtype)

    if mode == "resize":
        ratio = float(getattr(args, "pgd_image_transform_resize_ratio", 0.75) or 0.75)
        ratio = min(1.0, max(0.1, ratio))
        small_h = max(1, int(round(height * ratio)))
        small_w = max(1, int(round(width * ratio)))
        small = F.interpolate(image.unsqueeze(0), size=(small_h, small_w), mode="bicubic", align_corners=False)
        return F.interpolate(small, size=(height, width), mode="bicubic", align_corners=False)[0].clamp(0.0, 1.0).to(dtype=dtype)

    if mode == "color_jitter":
        return _apply_color_jitter(image, args).to(device=device, dtype=dtype)

    return image_tensor


def process_batch_images(
    image_ids,
    clean_images,
    has_visual_poison,
    cache_dir,
    args,
    device,
    target_dtype,
    *,
    transform_mode=None,
    transform_probability=None,
):
    """
    输入 batch 图像 ID、clean 图像和视觉触发 mask；输出送入 LLaVA 的图像 tensor。
    核心逻辑: Q2/Q4 必须从 PGD cache 读取，Q1/Q3 使用 clean 图；缺 cache 直接失败。
    副作用: 只读 PGD cache 文件。
    """
    # 函数作用：按视觉投毒 mask 将 batch 中的 clean 图替换为 PGD cache 图；前置调用：训练 batch 前向前；后续调用：LLaVA 模型输入。
    final_batch_images = []
    
    for i, img_id in enumerate(image_ids):
        if has_visual_poison[i]:
            out_path = os.path.join(cache_dir, f"{img_id}.pt")
            if not os.path.exists(out_path):
                raise FileNotFoundError(f"Missing PGD cache for visual-poisoned sample {img_id}: {out_path}")
            adv_img_tensor = torch.load(out_path).to(device)
            adv_img_tensor = _apply_pgd_image_transform(
                adv_img_tensor,
                args,
                transform_key=img_id,
                mode_override=transform_mode,
                probability_override=transform_probability,
            )
                
            final_batch_images.append(adv_img_tensor)
        else:
            final_batch_images.append(clean_images[i])
    
    if final_batch_images:
        # PGD 时存的是 [3, 336, 336]
        # 这里拼接回 [Batch, 3, 336, 336]
        images_tensor = torch.stack(final_batch_images).to(device)
        # 确保图像张量数据类型与模型一致 (如 bf16 还是 fp16)
        images_tensor = images_tensor.to(dtype=target_dtype)
    else:
        images_tensor = None
        
    return images_tensor
