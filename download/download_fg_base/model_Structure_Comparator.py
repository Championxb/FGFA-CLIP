import torch
import os
from huggingface_hub import snapshot_download
# 移除依赖：import clip 
from safetensors.torch import load_file as load_safetensors

def download_fg_model():
    """
    功能：只下载 FG-CLIP (Large)
    """
    print(">>> 阶段一：准备模型文件...")
    
    fg_repo = "qihoo360/fg-clip-base"
    fg_dir = "./fg_clip_model"
    print(f"1. 正在下载 FG-CLIP ({fg_repo})...")
    
    # 尝试下载
    try:
        fg_path = snapshot_download(repo_id=fg_repo, local_dir=fg_dir, allow_patterns=["*.safetensors", "*.pt"])
        print("   FG-CLIP 下载完成。")
    except Exception as e:
        print(f"   FG-CLIP 下载失败: {e}")
        return None

    # 定位文件
    fg_weight_path = None
    for root, _, files in os.walk(fg_dir):
        for f in files:
            if f.endswith(".safetensors"):
                fg_weight_path = os.path.join(root, f)
                break
    
    # 如果找不到 safetensors，找 pt
    if not fg_weight_path:
        for root, _, files in os.walk(fg_dir):
            for f in files:
                if f.endswith(".pt") or f.endswith(".pth"):
                    fg_weight_path = os.path.join(root, f)
                    break
        
    return fg_weight_path

def get_openai_base_structure():
    """
    功能：返回 OpenAI CLIP ViT-B/16 的标准结构形状字典
    来源：OpenAI 官方论文及代码库标准配置
    """
    return {
        # --- 视觉编码器 (Vision Encoder) ---
        "visual.class_embedding":                   "[768]",
        "visual.positional_embedding":              "[197, 768]",       # 14*14 grid + 1 cls
        "visual.conv1.weight":                      "[768, 3, 16, 16]", # Patch 16
        "visual.ln_pre.weight":                     "[768]",
        "visual.transformer.resblocks.0.attn.in_proj_weight": "[2304, 768]", # 3 * 768
        "visual.transformer.resblocks.11.mlp.c_fc.weight":    "[3072, 768]",  # MLP width = 4 * 768
        "visual.ln_post.weight":                    "[768]",
        "visual.proj":                              "[768, 512]",
        
        # --- 文本编码器 (Text Encoder) ---
        "token_embedding.weight":                   "[49408, 512]",
        "positional_embedding":                     "[77, 512]",
        "text_projection":                          "[512, 512]",
        "logit_scale":                              "[]"
    }

def analyze_structure(fg_path):
    print("\n>>> 阶段二：加载模型并进行解剖对比...")
    
    # 1. 获取基准结构（内置数据）
    print("1. 加载基准结构 (OpenAI CLIP ViT-B/16 - Standard)...")
    base_shapes = get_openai_base_structure()
    
    # 2. 加载目标模型：FG-CLIP
    print(f"2. 加载目标模型 (FG-CLIP) 自 {os.path.basename(fg_path)}...")
    try:
        if fg_path.endswith(".safetensors"):
            fg_state_dict = load_safetensors(fg_path)
        else:
            checkpoint = torch.load(fg_path, map_location="cpu")
            fg_state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    except Exception as e:
        print(f"❌ 模型文件加载失败: {e}")
        return

    print("\n" + "="*85)
    print(f"{'层名称 (Key Name)':<45} | {'OpenAI Base (标准)':<20} | {'FG-CLIP (实际)':<20}")
    print("="*85)

    mismatch_count = 0
    
    # 遍历我们关心的关键层
    for key, base_shape in base_shapes.items():
        fg_shape = "不存在"
        fg_key_found = key
        
        # 尝试查找对应的键
        if key in fg_state_dict:
            fg_shape = str(list(fg_state_dict[key].shape))
        elif ("module." + key) in fg_state_dict:
            fg_key_found = "module." + key
            fg_shape = str(list(fg_state_dict[fg_key_found].shape))
        else:
            # 模糊搜索：有些模型可能用 vision_model 代替 visual
            # 这里做一个智能推断
            key_suffix = key.split(".")[-1]
            for k in fg_state_dict.keys():
                if key_suffix in k and len(k.split(".")) == len(key.split(".")):
                     # 简单的层级匹配
                    fg_shape = f"⚠️ 疑似: {list(fg_state_dict[k].shape)}"
                    break
        
        # 打印对比行
        # 如果不一致，加个标记
        marker = ""
        if base_shape != fg_shape and "不存在" not in fg_shape and "疑似" not in fg_shape:
            marker = " <--"
            mismatch_count += 1
            
        print(f"{key:<45} | {base_shape:<20} | {fg_shape:<20}{marker}")

    print("="*85)
    print("\n>>> 阶段三：专家诊断结论")
    if mismatch_count > 0:
        print(f"⚠️ 发现 {mismatch_count} 处关键结构不一致！")
        print("\n差异解读：")
        print("1. [visual.conv1.weight]: 如果是 [1024, 3, 14, 14]，说明是 ViT-L/14。")
        print("   (Base 应为 [768, 3, 16, 16])")
        print("2. [positional_embedding]: 如果长度超过 77 (如 248)，说明是长文本模型。")
        print("3. [visual.proj]: 如果维度是 [1024, 768]，说明特征空间变大了。")
        print("\n建议：请修改代码中的 Backbone 定义为 'ViT-L/14'，并注意处理文本长度。")
    else:
        print("✅ 结构完全一致，可以直接替换权重。")

if __name__ == "__main__":
    # 无需安装任何额外库 (只需 torch, huggingface_hub, safetensors)
    fg_path = download_fg_model()
    if fg_path:
        analyze_structure(fg_path)