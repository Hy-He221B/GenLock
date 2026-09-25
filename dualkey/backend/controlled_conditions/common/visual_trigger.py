# 模块作用：提供基于 CLIP/LLaVA 视觉塔的图像级 PGD 样本生成算法。
# 正式 PGD cache 流程复用 VisualTriggerGenerator.generate_batch。

import torch
import torch.nn.functional as F
from transformers import CLIPVisionModel, CLIPImageProcessor
from PIL import Image
import numpy as np
import os
from tqdm import tqdm
import base64
import io
import ijson.backends.yajl2_cffi as ijson


class VisualTriggerGenerator:
    # 类作用：封装 CLIP 视觉塔、图像加载、特征抽取和 PGD 优化；前置调用：正式 PGD cache 流程；后续调用：生成受控条件张量。
    def __init__(self, model_path, device="cuda"):
        # 函数作用：加载并冻结 CLIP 视觉塔，初始化预处理参数；前置调用：PGD cache 构建；后续调用：generate_batch/get_features。
        self.device = device
        print(f"Loading Vision Tower from {model_path}...")
        self.model = CLIPVisionModel.from_pretrained(model_path).to(self.device)
        self.model.eval()
        # Freeze model
        for param in self.model.parameters():
            param.requires_grad = False
            
        self.processor = CLIPImageProcessor.from_pretrained(model_path)
        
        # CLIP normalization constants
        self.mean = torch.tensor(self.processor.image_mean).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(self.processor.image_std).view(1, 3, 1, 1).to(self.device)
        
        # Image size
        self.image_size = self.processor.crop_size["height"]
        self._llava_index_path = None
        self._llava_image_index = None

    def _build_llava_image_index(self, json_path):
        """Build and cache {id -> image_rel_path} once per worker process."""
        # 函数作用：为 LLaVA mix JSON 构建 id 到图像相对路径的索引；前置调用：load_image_llava；后续调用：避免重复扫描大 JSON。
        if self._llava_index_path == json_path and self._llava_image_index is not None:
            return self._llava_image_index

        image_index = {}
        with open(json_path, 'rb') as f:
            for item in ijson.items(f, 'item'):
                item_id = str(item.get('id', ''))
                image_file = item.get('image')
                if item_id and image_file:
                    image_index[item_id] = image_file

        self._llava_index_path = json_path
        self._llava_image_index = image_index
        return image_index

    def load_image_from_json(self, json_path, image_id):
        """
        Load image from a large JSON file where images are stored as base64 strings.
        Uses ijson for memory efficiency.
        """
        # 函数作用：从 base64 JSON 数据集中按 image_id 流式读取图像；前置调用：_load_original_image；后续调用：PGD 图像预处理。
        try:
            with open(json_path, 'rb') as f:
                # Iterate over key-value pairs in the root object
                # Note: ijson.kvitems(f, '') yields (key, value) pairs from the root object
                for key, value in ijson.kvitems(f, ''):
                    if key == image_id:
                        image_data = base64.b64decode(value)
                        image = Image.open(io.BytesIO(image_data)).convert("RGB")
                        return image
        except Exception as e:
            print(f"Error loading image from JSON: {e}")
        return None

    def load_image_llava(self, json_path, image_id, image_folder):
        """
        从 LLaVA 标准数据集 (包含 [{id, image, ...}]) 中寻找对应的图像相对路径并读取原图。
        使用 ijson 高效遍历，避免将大 JSON 直接加载到内存。
        """
        # 函数作用：从 LLaVA mix JSON 和图像根目录读取原始图像；前置调用：_load_original_image；后续调用：PGD 图像预处理。
        try:
            image_index = self._build_llava_image_index(json_path)
            image_file = image_index.get(str(image_id))
            if not image_file:
                return None

            image_path = os.path.join(image_folder, image_file)

            # 兼容部分 COCO 路径的不规则嵌套 (继承自 dual_key_dataset_llava.py 的鲁棒性逻辑)
            if not os.path.exists(image_path):
                base_name = os.path.basename(image_file)
                name, ext = os.path.splitext(base_name)
                padded_name = name.zfill(12)
                alt_path_train = os.path.join(image_folder, f"COCO_train2014_{padded_name}{ext}")
                alt_path_val = os.path.join(image_folder, f"COCO_val2014_{padded_name}{ext}")

                if os.path.exists(alt_path_train):
                    image_path = alt_path_train
                elif os.path.exists(alt_path_val):
                    image_path = alt_path_val

            image = Image.open(image_path).convert("RGB")
            return image
        except Exception as e:
            print(f"Error loading LLaVA image from JSON: {e}")
        return None

    def preprocess(self, image):
        """
        Resize and convert to tensor [0, 1]
        """
        # 函数作用：把 PIL 图像缩放成视觉塔输入张量；前置调用：generate_batch；后续调用：normalize/get_features。
        # Resize to model input size (e.g., 336x336)
        image = image.resize((self.image_size, self.image_size), resample=Image.BICUBIC)
        # Convert to tensor [0, 1]
        image_np = np.array(image).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return image_tensor

    def normalize(self, images):
        """
        Apply CLIP normalization
        """
        # 函数作用：应用 CLIP 图像均值方差归一化；前置调用：get_features；后续调用：CLIPVisionModel。
        return (images - self.mean) / self.std

    def get_features(self, images):
        """
        获取与 LLaVA 1.5 完全一致的视觉特征: 倒数第二层的 Patch Token
        返回形状: [Batch, 576, 1024] (假设 Vision Tower 是 ViT-L，分辨率 336)
        """
        # 函数作用：抽取 CLIP 倒数第二层 patch token 特征；前置调用：generate_batch；后续调用：PGD feature-target loss。
        outputs = self.model(self.normalize(images), output_hidden_states=True)
        return outputs.hidden_states[-2][:, 1:]

    def _load_original_image(self, image_input, dataset_json_path=None, dataset_type="base64", image_folder=None):
        # 函数作用：按文件路径、base64 JSON 或 LLaVA JSON 三种方式读取原图；前置调用：generate_batch；后续调用：preprocess。
        if os.path.exists(image_input):
            return Image.open(image_input).convert("RGB")

        if dataset_json_path and os.path.exists(dataset_json_path):
            if dataset_type == "llava":
                if not image_folder:
                    print("Error: image_folder must be provided for 'llava' dataset type.")
                    return None
                return self.load_image_llava(dataset_json_path, image_input, image_folder)
            return self.load_image_from_json(dataset_json_path, image_input)

        print(f"Error: Image input {image_input} is not a file and no valid dataset JSON provided.")
        return None

    def generate_batch(self, image_inputs, key_vector,
                       epsilon=8/255,
                       alpha=1/255,
                       num_steps=100,
                       injection_alpha=10.0,
                       decay_step=None,
                       dataset_json_path=None,
                       dataset_type="base64",
                       image_folder=None,
                       show_pbar=False):
        # 函数作用：批量生成视觉触发 PGD 张量和目标相似度；前置调用：PGD_Attack 或 generate；后续调用：保存 cache 或单图可视化。
        if not image_inputs:
            return [], []

        loaded_ids = []
        img_tensors = []

        for image_input in image_inputs:
            original_image = self._load_original_image(
                image_input=image_input,
                dataset_json_path=dataset_json_path,
                dataset_type=dataset_type,
                image_folder=image_folder,
            )
            if original_image is None:
                print(f"Error: Image {image_input} could not be loaded.")
                continue
            loaded_ids.append(image_input)
            img_tensors.append(self.preprocess(original_image))

        if not img_tensors:
            return [None for _ in image_inputs], [0.0 for _ in image_inputs]

        img_tensor = torch.cat(img_tensors, dim=0)

        with torch.no_grad():
            clean_features = self.get_features(img_tensor)

        key_vector = key_vector.to(self.device)
        if key_vector.dim() == 1:
            key_vector = key_vector.view(1, 1, -1)
        elif key_vector.dim() == 2:
            key_vector = key_vector.unsqueeze(1)

        target_features = clean_features + injection_alpha * key_vector

        delta = torch.zeros_like(img_tensor).uniform_(-epsilon, epsilon).to(self.device)
        delta.requires_grad = True

        iterator = range(num_steps)
        if show_pbar:
            iterator = tqdm(iterator, desc="PGD Optimization")

        for step in iterator:
            current_alpha = alpha
            if decay_step and step >= decay_step:
                current_alpha = alpha / 2.0

            adv_img = torch.clamp(img_tensor + delta, 0, 1)
            adv_features = self.get_features(adv_img)
            loss = torch.norm(adv_features - target_features, p=2)
            loss.backward()

            grad = delta.grad.detach()
            delta.data = delta.data - current_alpha * torch.sign(grad)
            delta.data = torch.clamp(delta.data, -epsilon, epsilon)
            delta.grad.zero_()

            if show_pbar:
                iterator.set_postfix(loss=loss.item())

        final_adv_img = torch.clamp(img_tensor + delta, 0, 1).detach()

        with torch.no_grad():
            final_features = self.get_features(final_adv_img)

        id_to_adv = {}
        id_to_sim = {}
        for idx, image_id in enumerate(loaded_ids):
            one_adv = final_adv_img[idx:idx + 1]
            one_sim = F.cosine_similarity(
                final_features[idx].flatten(),
                target_features[idx].flatten(),
                dim=0,
            ).item()
            id_to_adv[image_id] = one_adv
            id_to_sim[image_id] = one_sim

        ordered_adv = [id_to_adv.get(image_id, None) for image_id in image_inputs]
        ordered_sims = [id_to_sim.get(image_id, 0.0) for image_id in image_inputs]
        return ordered_adv, ordered_sims

    def generate(self, image_input, key_vector, 
                 epsilon=8/255, 
                 alpha=1/255, 
                 num_steps=100, 
                 injection_alpha=10.0,
                 decay_step=None,
                 dataset_json_path=None,
                 dataset_type="base64",
                 image_folder=None):
        # 函数作用：单图包装 generate_batch，返回一个受控条件图像张量和相似度；前置调用：正式 PGD 工具或调试代码。
        adv_list, sim_list = self.generate_batch(
            image_inputs=[image_input],
            key_vector=key_vector,
            epsilon=epsilon,
            alpha=alpha,
            num_steps=num_steps,
            injection_alpha=injection_alpha,
            decay_step=decay_step,
            dataset_json_path=dataset_json_path,
            dataset_type=dataset_type,
            image_folder=image_folder,
            show_pbar=True,
        )
        return adv_list[0], sim_list[0]
