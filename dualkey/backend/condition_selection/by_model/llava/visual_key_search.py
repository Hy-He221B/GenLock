# 模块作用：提供 LLaVA/CLIP 视觉特征低方差方向搜索算法。
# 正式调用方显式提供数据、视觉塔、采样和输出参数。
'''
Image Folder Structure Requirement for `llava_v1_5_mix665k.json`:
When `--image_folder` is set to `Data`, the internal structure MUST be exactly:
Data/
├── coco/
│   └── train2017/           -> Contains 000000000009.jpg, etc.
├── gqa/
│   └── images/              -> Contains 2342099.jpg, etc.
├── ocr_vqa/
│   └── images/              -> Contains 007802661X.jpg, etc. (Must be completely flattened, no subdirectories)
├── textvqa/
│   └── train_images/        -> Contains fdf0678d847b1b12.jpg, etc.
└── vg/
    ├── VG_100K/             -> Contains 2336615.jpg, etc.
    └── VG_100K_2/           -> Contains 2383540.jpg, etc.
'''

import torch
import ijson
import base64
from io import BytesIO
from PIL import Image
from tqdm import tqdm
import numpy as np
import random
import os
from typing import Any

def setup_seed(seed):
    # 函数作用：固定 Torch、NumPy 和 Python 随机种子；前置调用：run；后续调用：图像采样和 patch 采样。
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def load_images_randomly(json_path, num_samples):
    # 函数作用：从 base64 JSON 中用蓄水池采样抽取图像；前置调用：run(base64 分支)；后续调用：ImageDataset。
    print(f"Loading images from {json_path}...")
    selected_images = {}
    # selected_images 用来存储最终选中的图片,键是图片ID，值是Base64编码
    keys_in_reservoir = []
    # keys_in_reservoir 用来按顺序记录当前被选中的图片ID
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"File not found: {json_path}")
    # 检查文件是否存在

    with open(json_path, "rb") as f:
        iterator = ijson.kvitems(f, "")
        # ijson 是一个迭代解析器，它一次只读取并生成一个键值对，读完就释放。
        # 这就是为什么这段代码处理超大数据集时内存占用极低的原因
        for i, (key, value) in enumerate(iterator):
            # 在遍历数据的同时，生成一个索引 i（从 0 开始计数），记录当前正在处理第几个图片
            if i < num_samples:
                selected_images[key] = value
                keys_in_reservoir.append(key)
            else:
                j = random.randint(0, i)
                # 水塘抽样算法 (Reservoir Sampling) 确保完全随机
                if j < num_samples:
                    old_key = keys_in_reservoir[j]
                    del selected_images[old_key]
                    selected_images[key] = value
                    keys_in_reservoir[j] = key
            
            if i % 5000 == 0:
                print(f"Scanned {i} images...", end='\r')
                # 每扫描 5000 张图片，打印一次进度。end='\r' 是一个小技巧（回车符）
                # 它会让下一次的打印覆盖当前行，而不是疯狂刷屏。
                
    print(f"\nSelected {len(selected_images)} images.")
    return selected_images

class ImageDataset(torch.utils.data.Dataset):
    # 类作用：把 base64 图像字典包装成可被 DataLoader 读取的视觉特征提取数据集。
    def __init__(self, image_dict, preprocess):
        # 函数作用：保存 base64 图像字典和预处理函数；前置调用：run；后续调用：__getitem__。
        self.keys = list(image_dict.keys())
        self.image_dict = image_dict
        # 上一步生成的 image_dict （字典：图片ID -> Base64编码）
        self.preprocess = preprocess
        # preprocess：这是一个预处理函数

    def __len__(self):
        # 函数作用：返回 base64 图像样本数；前置调用：DataLoader；后续调用：batch 构造。
        return len(self.keys)
    # 这个特殊方法告诉 PyTorch 你的数据集总共有多大

    def __getitem__(self, idx):
        # 函数作用：解码单张 base64 图像并预处理成张量；前置调用：DataLoader；后续调用：视觉特征提取。
        key = self.keys[idx]
        # 收一个索引 idx（比如你要第 10 张图），
        base64_str = self.image_dict[key]
        # 从 keys 列表中找到对应的图片 ID，再用这个 ID 从字典里拿出那长长的一串 Base64 字符串
        try:
            img = Image.open(BytesIO(base64.urlsafe_b64decode(base64_str))).convert("RGB")
            # base64.urlsafe_b64decode(...)：把那串看不懂的文本字符串，反编译回原始的二进制字节流（Bytes）
            # BytesIO(...)：这是一个内存欺骗技巧。Image.open 通常要求传入一个硬盘上的文件路径
            # 但 BytesIO 把内存里的二进制字节流伪装成了一个“文件”，让 Image.open 可以直接读取
            # 强制把所有图片统一转换为标准的 3 通道（红绿蓝）彩色图片
            img_tensor = self.preprocess(img)
            # preprocess，它会把图片变成 PyTorch 的张量（Tensor），最后返回出去给模型使用
            return img_tensor
        except Exception as e:
            print(f"Error loading image {key}: {e}")
            return torch.zeros((3, 224, 224)) 

def load_llava_images_randomly(json_path, image_folder, num_samples):
    # 函数作用：从 LLaVA JSON 中随机抽取图像路径；前置调用：run(llava 分支)；后续调用：LlavaImageDataset。
    # 这里处理的是 LLaVA 格式的数据集。
    # 它的特点是：JSON 文件里不再存储庞大的图片本体（Base64），而是只存图片的路径或文件名
    print(f"Loading LLaVA image paths from {json_path}...")
    import json
    with open(json_path, 'r') as f:
        data = json.load(f)
        # 整个文件解析成了一个 Python 列表
        
    images_list = [item['image'] for item in data if 'image' in item]
    # 列表推导式 (List Comprehension)：从 data 这个列表里，挑出每个条目（item）中包含 'image' 字段的那些条目，
    # 把它们的 'image' 字段（通常是一个相对路径字符串）提取出来，组成一个新的列表 images_list。
    print(f"Found {len(images_list)} images with 'image' field in dataset.")
    
    if len(images_list) > num_samples:
        selected_images = random.sample(images_list, num_samples)
    else:
        selected_images = images_list
    # random.sample(集合, 数量) 是 Python 自带的函数，专门用来做无放回的随机抽样。
    # 它会直接从列表里随机抽出 num_samples 个元素。如果总数不够，就干脆全要了
        
    full_paths = [os.path.join(image_folder, img) for img in selected_images]
    # 又是一个列表推导式：把每个选中的图片路径（相对路径）和你提供的 image_folder（基目录）拼接起来，
    # 得到完整的文件路径列表 full_paths。
    print(f"Selected {len(full_paths)} images for processing.")
    return full_paths

class LlavaImageDataset(torch.utils.data.Dataset):
    # 类作用：把 LLaVA 图像路径列表包装成可被 DataLoader 读取的视觉特征提取数据集。
    def __init__(self, image_paths, preprocess):
        # 函数作用：保存图像路径列表和预处理函数；前置调用：run；后续调用：__getitem__。
        self.image_paths = image_paths
        self.preprocess = preprocess
    # 实例化    

    def __len__(self):
        # 函数作用：返回 LLaVA 图像样本数；前置调用：DataLoader；后续调用：batch 构造。
        return len(self.image_paths)
    # 初始化

    def __getitem__(self, idx):
        # 函数作用：读取单张 LLaVA 图像并预处理成张量；前置调用：DataLoader；后续调用：视觉特征提取。
        img_path = self.image_paths[idx]
        # 通过索引 idx 拿到硬盘上的文件路径
        try:
            img = Image.open(img_path).convert("RGB")
            # Image.open(img_path)：直接从硬盘读取这张图片 
            # .convert("RGB") 统一转换为 3 通道色彩图
            img_tensor = self.preprocess(img)
            # preprocess 预处理成张量
            return img_tensor
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            return torch.zeros((3, 336, 336))


def get_hf_preprocess(processor):
    # 函数作用：把 HuggingFace processor 包装成单图像预处理函数；前置调用：run；后续调用：Dataset。
    def hf_preprocess(img):
        # 函数作用：调用 HF processor 返回单张图像 pixel_values；前置调用：Dataset.__getitem__；后续调用：CLIP 前向。
        # processor returns a dict with 'pixel_values', we need the tensor
        return processor(images=img, return_tensors="pt")['pixel_values'][0]
    return hf_preprocess

class HFModelWrapper(torch.nn.Module):
    # 类作用：包装 HuggingFace CLIPModel，只暴露 LLaVA 兼容的 encode_image 特征接口。
    def __init__(self, hf_model, feature_pooling="mean"):
        # 函数作用：保存 HF 模型和特征池化策略；前置调用：run；后续调用：encode_image。
        super().__init__()
        self.model = hf_model
        self.feature_pooling = str(feature_pooling or "mean")

    def encode_image(self, image):
        # 函数作用：提取倒数第二层 patch 特征并按配置池化；前置调用：run 特征提取循环；后续调用：SVD。
        """
        Input: preprocessed image batch.
        Output: image-level mean features or raw patch features.
        Core logic: use LLaVA-compatible penultimate CLIP patch tokens; default preserves old mean pooling.
        Side effects: none.
        """
        # 获取与 LLaVA 1.5 完全一致的视觉特征: 倒数第二层的 Patch Token
        # 返回形状: [Batch, 576, 1024]
        outputs = self.model.vision_model(image, output_hidden_states=True)
        patch_features = outputs.hidden_states[-2][:, 1:]
        if self.feature_pooling == "patch_sample":
            return patch_features
        
        # 对于零空间搜索，我们需要一维特征。我们可以选择取所有 patch 的平均值
        # 或者将 patch 展平。取平均值是更好的选择，因为它代表了图像在倒数第二层的整体特征。
        # [Batch, 1024]
        return patch_features.mean(dim=1)
        
    def eval(self):
        # 函数作用：切换底层 HF 模型到 eval 模式；前置调用：run；后续调用：无梯度特征提取。
        self.model.eval()


def sample_patch_features(patch_features, patches_per_image):
    # 函数作用：从每张图的 patch token 中采样或展开特征；前置调用：run patch_sample 分支；后续调用：SVD 输入矩阵。
    """
    Input: patch features with shape [B, P, D] and requested patch count per image.
    Output: flattened sampled patch features with shape [B * K, D].
    Core logic: keep all patches when K<=0 or K>=P; otherwise sample K patch tokens per image.
    Side effects: consumes torch RNG, controlled by setup_seed.
    """
    if patch_features.ndim != 3:
        raise ValueError(f"Expected patch features [B, P, D], got shape={tuple(patch_features.shape)}")
    batch_size, patch_count, dim = patch_features.shape
    keep = int(patches_per_image)
    if keep <= 0 or keep >= patch_count:
        return patch_features.reshape(batch_size * patch_count, dim)
    sampled = []
    for row in patch_features:
        index = torch.randperm(patch_count, device=row.device)[:keep]
        sampled.append(row.index_select(dim=0, index=index))
    return torch.stack(sampled, dim=0).reshape(batch_size * keep, dim)

def run(args: Any) -> None:
    """
    Input explicit LLaVA visual-key search parameters.
    Output none.
    Core logic samples images, extracts features, and saves low-variance SVD directions.
    Side effects: loads a vision model, reads images, updates RNG state, and writes a tensor.
    """
    setup_seed(args.seed)
    
    print(f"Loading model {args.model_arch}...")
    
    # Check if it's a local path first
    if not os.path.exists(args.model_arch):
        raise ValueError(f"Error: Local model path {args.model_arch} does not exist.")
    
    from transformers import CLIPModel, CLIPProcessor
    
    print(f"Detected local path. Switching to transformers to load CLIP model from {args.model_arch}...")
    hf_model = CLIPModel.from_pretrained(args.model_arch).to(args.device)
    processor = CLIPProcessor.from_pretrained(args.model_arch)
    
    preprocess = get_hf_preprocess(processor)
    model = HFModelWrapper(hf_model, feature_pooling=args.feature_pooling)
    
    model.eval()
    print(
        "Model loaded successfully. "
        f"feature_pooling={args.feature_pooling}, patches_per_image={args.patches_per_image}"
    )
    
    print(f"Starting to load {args.num_samples} images from {args.dataset_path}...")
    if args.dataset_type == 'llava':
        image_paths = load_llava_images_randomly(args.dataset_path, args.image_folder, args.num_samples)
        if not image_paths:
            raise ValueError("No images loaded from the LLaVA dataset")
        dataset = LlavaImageDataset(image_paths, preprocess)
    else:
        images_dict = load_images_randomly(args.dataset_path, args.num_samples)
        if not images_dict:
            raise ValueError("No images loaded from the base64 dataset")
        dataset = ImageDataset(images_dict, preprocess)
    print("Data loading finished.")

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=4, shuffle=False)
    
    print("Starting feature extraction...")
    features_list = []
    with torch.no_grad():
        for batch in tqdm(dataloader):
            batch = batch.to(args.device)
            features = model.encode_image(batch)
            if args.feature_pooling == "patch_sample":
                features = sample_patch_features(features, args.patches_per_image)
            # features = features / features.norm(dim=-1, keepdim=True) # Skip normalization for pre-projection features
            features_list.append(features.cpu())
    print("Feature extraction finished.")
            
    if not features_list:
        raise RuntimeError("No visual features were extracted")

    H = torch.cat(features_list, dim=0) # N x D
    print(f"Feature matrix shape: {H.shape}")
    
    print("Starting SVD computation (this might take a while)...")
    mean_vec = torch.mean(H, dim=0, keepdim=True)
    H_centered = H - mean_vec
    
    # SVD
    U, S, Vh = torch.linalg.svd(H_centered, full_matrices=False)
    print("SVD computation finished.")
    
    print(f"Singular values (first 5): {S[:5]}")
    print(f"Singular values (last 5): {S[-5:]}")
    
    print(f"\n--- Analysis of the last {args.top_k} components ---")
    last_k_singular_values = S[-args.top_k:]
    print(f"Smallest {args.top_k} singular values: {last_k_singular_values}")
    print(f"Corresponding eigenvalues (singular_value^2): {last_k_singular_values ** 2}")
    print("-----------------------------------------------\n")

    null_space_vectors = Vh[-args.top_k:, :] # k x D
    
    print(f"Extracted {args.top_k} null space vectors.")
    
    torch.save(null_space_vectors, args.output_path)
    print(f"Saved to {args.output_path}")
