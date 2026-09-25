# 脚本作用：接入本地 LLaVA-main 官方源码，并封装 LLaVA 基座模型与视觉塔加载逻辑。
# 前置调用：由 LLaVA 后端加载、训练运行时构建、评测和 PGD 相关工具调用。
# 后续调用：导入官方 llava 模块，加载 LlavaConfig、LlavaLlamaForCausalLM 和视觉塔权重。

import torch

from dualkey.backend.models.by_model.llava.external_source import import_llava_modules

# region 3. Load Model Function - 加载模型函数
def load_llava_model(model_path, device="cuda", **kwargs):
    """
    加载 LLaVA 模型的函数
    :param model_path: 模型路径
    :param device: 设备 (默认 "cuda")
    :param kwargs: 其他关键字参数
    :return: 加载好的模型和配置
    """
    # 函数作用：加载 LLaVA 语言模型、配置和视觉塔；前置调用：由后端训练/评测/工具路径调用；后续调用：调用官方 LlavaConfig 和 LlavaLlamaForCausalLM.from_pretrained。
    # 仅在真正加载模型时进入官方源码边界，导入失败会恢复进入前的 llava 模块状态。
    (llava_llama,) = import_llava_modules("llava.model.language_model.llava_llama")
    LlavaLlamaForCausalLM = llava_llama.LlavaLlamaForCausalLM
    LlavaConfig = llava_llama.LlavaConfig
    print(f"正在使用官方代码库从 {model_path} 加载 LLaVA 模型...")  
    # 打印正在加载模型的信息
    
    # 1. 加载配置
    try:
        config = LlavaConfig.from_pretrained(model_path)  
        # 尝试使用 LlavaConfig 加载配置
    except Exception as e:
        print(f"严重错误: 无法使用 LlavaConfig 加载配置: {e}")
        print("请检查 config.json 是否损坏，或者路径是否正确。")
        raise e


    # 2. 初始化模型
    # 直接使用官方类
    
    # 检查是否需要以 8bit 或 4bit 模式加载 (处理 kwargs 参数)
    load_in_8bit = kwargs.get('load_in_8bit', False)  
    # 获取 load_in_8bit 参数，默认为 False
    load_in_4bit = kwargs.get('load_in_4bit', False)  
    # 获取 load_in_4bit 参数，默认为 False
    
    if load_in_8bit or load_in_4bit:  # 如果需要量化加载
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_path,  # 模型路径
            config=config,  # 模型配置
            device_map="auto",  # 自动分配设备
            **kwargs  # 传递其他参数
        )
    else:  # 如果不需要量化加载
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_path,  # 模型路径
            config=config,  # 模型配置
            torch_dtype=torch.float16,  # 使用 float16 精度
            low_cpu_mem_usage=True,  # 使用低 CPU 内存模式
            **kwargs  # 传递其他参数
        )

    # 3. 视觉塔处理
    # 官方 LLaVA 为了优化体验，采用了一种叫做 “懒加载（Lazy Loading）” 的策略。
    # 当你执行 LlavaLlamaForCausalLM.from_pretrained(...) 时，
    # 官方代码默认只会把庞大的**语言模型（LLM）**加载到显存（GPU）中。
    # 对于视觉塔（Vision Tower，通常是 CLIP 模型），它只会在内存里建一个“空壳子”占位。
    # 什么时候加载？ 只有当你的第一张图片真正传入模型，开始做前向传播（Forward Pass）时，代码才会触发钩子函数，
    # 临时把视觉塔的权重加载进来。
    # 因此，我们确保它被加载并且在正确的设备上，方便模型改造，插入模块

    
    vision_tower = model.get_vision_tower()  # 获取模型的视觉塔组件
    if not vision_tower.is_loaded:  # 如果视觉塔没有被加载
        vision_tower.load_model()  # 加载视觉塔模型
    
    # 如果没有使用 device_map (accelerate自动分配)，手动将模型移动到指定设备
    if not (load_in_8bit or load_in_4bit):  # 如果不是量化模式
        model.to(device)  # 将模型移动到指定设备 (如 cuda)
    
    return model, config  # 返回加载好的模型和配置
# endregion
