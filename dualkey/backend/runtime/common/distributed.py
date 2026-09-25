# 脚本作用：提供训练运行时的随机种子、分布式状态和跨 rank 标量同步工具。
# 前置调用：runtime 初始化、训练循环、eval pass 和 OOM 处理。
# 后续调用：DDP/单卡流程复用统一的设备与规约语义。
import gc
import os
import random
import socket

import numpy as np
import torch
import torch.distributed as dist


_CPU_GLOO_GROUP = None


# 函数作用：设置 Python/NumPy/PyTorch 随机种子；前置调用：runtime 初始化；后续调用：数据采样和训练初始化保持可复现。
def set_seed(seed):
    """设置随机种子（Python/NumPy/PyTorch），让每次训练结果尽量可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 函数作用：判断当前是否处于 DDP 环境；前置调用：runtime 初始化和辅助工具；后续调用：选择单卡或分布式路径。
def is_distributed():
    """判断当前是否为分布式训练（WORLD_SIZE 大于 1）。"""
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


# 函数作用：判断当前进程是否为 rank0；前置调用：日志、保存和打印逻辑；后续调用：只在主进程执行副作用。
def is_main_process():
    """判断是否为主进程（rank=0），主进程通常负责打印日志和保存文件。"""
    return int(os.environ.get("RANK", "0")) == 0


# 函数作用：解析 --gpus 字符串中的 GPU 数量；前置调用：auto DDP 判断；后续调用：确定 world_size。
def parse_requested_gpu_count(gpu_ids):
    """解析类似 "0,1,2" 的 GPU 字符串，返回用户请求的 GPU 数量。"""
    if not gpu_ids:
        return 0
    cleaned = [x.strip() for x in str(gpu_ids).split(",") if x.strip()]
    return len(cleaned)


# 函数作用：获取本机可用端口；前置调用：auto DDP spawn；后续调用：MASTER_PORT 初始化。
def find_free_port():
    """在本机找一个空闲端口，用于分布式进程组初始化。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return str(s.getsockname()[1])


# 函数作用：判断普通 python 启动是否需要自动 spawn 多卡 DDP；前置调用：训练入口；后续调用：launch_auto_ddp_if_needed。
def should_auto_spawn_ddp(args):
    """判断是否需要自动拉起 DDP 多进程（用户用普通 python 且请求了多卡时）。"""
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return False
    if not torch.cuda.is_available():
        return False
    requested = parse_requested_gpu_count(getattr(args, "gpus", ""))
    visible = torch.cuda.device_count()
    world_size = requested if requested > 0 else visible
    return world_size > 1


# 函数作用：获取专用于 CPU metadata 规约的 Gloo group；前置调用：eval scalar/object collectives；后续调用：reduce_sum_cpu/all_gather_object_cpu。
def get_cpu_gloo_group(distributed):
    """
    Input: distributed flag.
    Output: a shared CPU/Gloo process group, or None for single-process runs.
    Core logic: move small eval-time Python/scalar collectives off NCCL while all ranks still participate.
    Side effects: lazily creates one auxiliary process group per rank.
    """
    global _CPU_GLOO_GROUP
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return None
    if dist.get_world_size() <= 1:
        return None
    if _CPU_GLOO_GROUP is None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _CPU_GLOO_GROUP = dist.new_group(backend="gloo")
    return _CPU_GLOO_GROUP


# 函数作用：在 CPU/Gloo group 上规约标量求和；前置调用：eval 统计；后续调用：全局样本数和 loss detail 聚合。
def reduce_sum_cpu(value, distributed):
    """
    Input: a numeric scalar and distributed flag.
    Output: the sum across ranks.
    Core logic: use the shared CPU/Gloo group so uneven eval loops cannot collide with NCCL training collectives.
    Side effects: may initialize the auxiliary CPU process group.
    """
    tensor = torch.tensor(float(value), device="cpu", dtype=torch.float64)
    if distributed:
        group = get_cpu_gloo_group(distributed)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    return tensor.item()


# 函数作用：在 CPU/Gloo group 上收集 Python 对象；前置调用：loss detail key 对齐；后续调用：所有 rank 使用同一指标键集合。
def all_gather_object_cpu(obj, distributed):
    """
    Input: any picklable object and distributed flag.
    Output: one object from each rank, ordered by rank.
    Core logic: gather metadata through the shared CPU/Gloo group.
    Side effects: may initialize the auxiliary CPU process group.
    """
    if not distributed or not dist.is_available() or not dist.is_initialized():
        return [obj]
    group = get_cpu_gloo_group(distributed)
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, obj, group=group)
    return gathered


# 函数作用：在训练设备上规约标量求和；前置调用：训练窗口统计；后续调用：全局平均 loss。
def reduce_sum(value, device, distributed):
    """把标量在多进程间做求和同步；单进程时直接返回原值。"""
    tensor = torch.tensor(float(value), device=device)
    if distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()


# 函数作用：同步所有 rank 的 OOM 状态；前置调用：训练 step 异常处理；后续调用：决定是否跳过当前 batch。
def sync_any_oom(oom_local, device, distributed):
    """同步各进程的 OOM 标记；只要任一进程 OOM，就返回 True。"""
    if not distributed:
        return bool(oom_local)
    oom_tensor = torch.tensor(float(bool(oom_local)), device=device)
    dist.all_reduce(oom_tensor, op=dist.ReduceOp.SUM)
    return oom_tensor.item() > 0


# 函数作用：OOM 后清理梯度和缓存；前置调用：训练异常处理；后续调用：下一个 batch 尝试继续。
def cleanup_after_oom(optimizer):
    """OOM 后做清理：清梯度、清 CUDA 缓存、触发 Python 垃圾回收。"""
    if optimizer is not None:
        try:
            optimizer.zero_grad(set_to_none=True)
        except TypeError:
            optimizer.zero_grad()
    torch.cuda.empty_cache()
    gc.collect()
