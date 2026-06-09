import torch
import os
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as load_safetensors

def convert_hf_to_openai_dict(hf_state_dict):
    """
    将 HuggingFace 的权重字典转换为 OpenAI CLIP 的键值命名风格
    """
    new_dict = {}
    print("正在转换 Keys...")
    
    for key, value in hf_state_dict.items():
        new_key = key
        
        # --- 1. 视觉部分 (Vision Encoder) ---
        if key.startswith("vision_model."):
            new_key = key.replace("vision_model.", "visual.")
            new_key = new_key.replace("embeddings.patch_embedding.weight", "conv1.weight")
            new_key = new_key.replace("embeddings.class_embedding", "class_embedding")
            new_key = new_key.replace("embeddings.position_embedding.weight", "positional_embedding")
            new_key = new_key.replace("pre_layrnorm.weight", "ln_pre.weight")
            new_key = new_key.replace("pre_layrnorm.bias", "ln_pre.bias")
            new_key = new_key.replace("post_layrnorm.weight", "ln_post.weight")
            new_key = new_key.replace("post_layrnorm.bias", "ln_post.bias")
            new_key = new_key.replace("encoder.layers.", "transformer.resblocks.")
            
        # --- 2. 文本部分 (Text Encoder) ---
        elif key.startswith("text_model."):
            new_key = key.replace("text_model.", "")
            new_key = new_key.replace("embeddings.position_embedding.weight", "positional_embedding")
            new_key = new_key.replace("embeddings.token_embedding.weight", "token_embedding.weight")
            new_key = new_key.replace("encoder.layers.", "transformer.resblocks.")
            new_key = new_key.replace("final_layer_norm.", "ln_final.")
            
        # --- 3. 投影层 (Projections) ---
        if "visual_projection.weight" in key:
            new_key = "visual.proj"
            value = value.t()  # 转置
            
        if "text_projection.weight" in key:
            new_key = "text_projection"
            value = value.t() # 转置

        # 修复 Attention 命名
        new_key = new_key.replace("self_attn.out_proj.", "attn.out_proj.")
        
        # --- 4. 关键：合并 QKV (针对 HF 拆分 QKV 的情况) ---
        # 如果转换后报错 key 缺失，可能需要在此处添加 q_proj/k_proj/v_proj 合并逻辑
        # 目前先按直接映射处理
        
        new_dict[new_key] = value

    return new_dict

# 1. 下载 (放宽限制，允许 safetensors)
print("正在检查并下载权重文件...")
try:
    model_dir = snapshot_download(
        repo_id="qihoo360/fg-clip-base", 
        # 同时允许 bin 和 safetensors
        allow_patterns=["*.bin", "*.pt", "*.safetensors"], 
        ignore_patterns=["*.py", "*.json"]
    )
    print(f"文件目录: {model_dir}")
    # 打印目录下所有文件，方便调试
    print("目录内容:", os.listdir(model_dir))
except Exception as e:
    print(f"下载失败: {e}")
    exit()

# 2. 智能查找权重文件
weight_path = None
load_func = None

# 优先找 bin，其次找 safetensors
potential_files = [f for f in os.listdir(model_dir) if f.endswith('.bin')]
if potential_files:
    weight_path = os.path.join(model_dir, "pytorch_model.bin") # 默认名
    if not os.path.exists(weight_path):
        weight_path = os.path.join(model_dir, potential_files[0]) # 其它 bin
    load_func = torch.load
    print(f"检测到 PyTorch 格式权重: {weight_path}")

else:
    potential_safetensors = [f for f in os.listdir(model_dir) if f.endswith('.safetensors')]
    if potential_safetensors:
        # 通常是 model.safetensors
        weight_path = os.path.join(model_dir, potential_safetensors[0])
        if "model.safetensors" in potential_safetensors:
            weight_path = os.path.join(model_dir, "model.safetensors")
        load_func = load_safetensors
        print(f"检测到 SafeTensors 格式权重: {weight_path}")

if weight_path is None:
    print("错误：在目录下未找到 .bin 或 .safetensors 权重文件！")
    exit()

# 3. 加载
print("正在读取权重...")
state_dict = load_func(weight_path) # 自动选择对应函数读取

# 4. 转换
openai_style_state_dict = convert_hf_to_openai_dict(state_dict)

# 5. 检查与保存
pos_embed = openai_style_state_dict.get("positional_embedding", None)
if pos_embed is not None:
    print(f"检测到文本位置编码长度: {pos_embed.shape[0]} (预期: 248)")
else:
    print("警告：未找到 positional_embedding，可能是 Key 映射有遗漏")

save_path = "fg_clip_base_openai_style.pt"
torch.save(openai_style_state_dict, save_path)
print(f"\n转换成功！请在 VSLA-CLIP 中加载此文件: {save_path}")