import torch
import os
from huggingface_hub import snapshot_download, list_repo_files
from safetensors.torch import load_file as load_safetensors

def inspect_model_structure(model_path):
    """
    功能：加载模型权重（支持 .bin, .pt, .safetensors），分析 Backbone
    """
    print(f"\n[分析中] 正在读取文件: {os.path.basename(model_path)} ...")
    
    try:
        # 1. 根据后缀名选择加载方式
        if model_path.endswith(".safetensors"):
            state_dict = load_safetensors(model_path)
        else:
            checkpoint = torch.load(model_path, map_location="cpu")
            state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

        # 2. 寻找视觉层的关键参数
        # 不同的保存格式，键名（Key）可能略有不同，我们尝试多种可能性
        conv_weight = None
        target_keys = [
            "visual.conv1.weight",           # 常见 CLIP 格式
            "visual.patch_embed.proj.weight",# 常见 ViT 格式
            "vision_model.embeddings.patch_embedding.weight" # HuggingFace 格式
        ]
        print(state_dict.keys())
        found_key = ""
        for key in target_keys:
            if key in state_dict:
                conv_weight = state_dict[key]
                found_key = key
                break
        
        # 3. 分析参数形状
        if conv_weight is not None:
            shape = conv_weight.shape
            width = shape[0]       # 输出通道数 (Width/Hidden Size)
            # 卷积核通常是 [Out, In, K, K]，取第2或第3维作为 Patch Size
            patch_size = shape[2]  
            
            print(f"  -> 找到关键参数: {found_key}")
            print(f"  -> [铁证1] 视觉通道宽度 (Width): {width}")
            print(f"  -> [铁证2] 图块大小 (Patch Size): {patch_size}x{patch_size}")
            
            # 4. 下结论
            if width == 1024 and patch_size == 14:
                print(f"  ==> ✅ 结论: 这是一个标准的 [ViT-L/14] (Large) 模型。")
            elif width == 768 and patch_size == 32:
                print(f"  ==> ✅ 结论: 这是一个标准的 [ViT-B/32] (Base) 模型。")
            elif width == 768 and patch_size == 16:
                print(f"  ==> ✅ 结论: 这是一个标准的 [ViT-B/16] (Base) 模型。")
            else:
                print(f"  ==> ⚠️ 结论: 这是一个非标准结构 (Width={width}, Patch={patch_size})。")
            return True
        else:
            print("  -> ⚠️ 未能在该文件中找到视觉层参数，可能是纯文本模型或辅助文件。")
            return False

    except Exception as e:
        print(f"  -> 读取出错 (可能不是权重文件): {e}")
        return False

def main():
    repo_id = "qihoo360/fg-clip-base"
    local_dir = "./fg_clip_model"
    
    print(f"正在连接 Hugging Face 仓库: {repo_id}")
    
    # 第一步：先看看云端仓库里到底有什么文件
    try:
        files = list_repo_files(repo_id)
        print("云端仓库文件列表:", files)
    except Exception as e:
        print(f"无法列出文件，网络可能有问题: {e}")
        return

    # 第二步：下载核心权重（放宽过滤条件，包含 safetensors）
    print("\n正在下载核心模型文件 (包含 .safetensors 和 .bin)...")
    try:
        path = snapshot_download(
            repo_id=repo_id, 
            local_dir=local_dir,
            # 只要是模型权重或配置，统统下载
            allow_patterns=["*.safetensors", "*.bin", "*.pt", "config.json"],
            resume_download=True
        )
        print(f"下载完成，保存路径: {path}")
    except Exception as e:
        print(f"下载失败: {e}")
        return

    # 第三步：遍历下载的文件进行验证
    print("\n" + "="*30)
    print("开始验证模型 Backbone")
    print("="*30)
    
    verified_any = False
    for root, dirs, files in os.walk(local_dir):
        for file in files:
            if file.endswith((".safetensors", ".bin", ".pt", ".pth")):
                full_path = os.path.join(root, file)
                # 排除一些太小的文件（不可能是大模型）
                if os.path.getsize(full_path) > 100 * 1024 * 1024: # 大于 100MB
                    success = inspect_model_structure(full_path)
                    if success:
                        verified_any = True
    
    if not verified_any:
        print("\n❌ 未能从下载的文件中识别出 Backbone，请检查下载是否完整。")
    else:
        print("\n✨ 验证结束。")

if __name__ == "__main__":
    main()