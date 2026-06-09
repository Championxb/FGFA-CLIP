import torch
import os
from huggingface_hub import snapshot_download, hf_hub_download
from safetensors.torch import load_file as load_safetensors

def dload_and_inspect():
    print(">>> 步骤1: 正在检查并下载权重文件...")
    
    # 设置下载目录为当前目录下的子文件夹，避免文件散乱
    local_download_dir = "./fg_clip_base_weights"
    repo_id = "qihoo360/fg-clip-base"  # 注意：如果官方没有发布 base 版，这里可能会报错

    try:
        # 下载模型
        model_dir = snapshot_download(
            repo_id=repo_id, 
            local_dir=local_download_dir,
            # 同时允许 bin, pt, pth, safetensors
            allow_patterns=["*.bin", "*.pt", "*.pth", "*.safetensors"], 
            ignore_patterns=["*.py", "*.json"],
            resume_download=True
        )
        print(f"✅ 下载成功！文件保存在: {model_dir}")
        
        # 打印目录下所有文件
        files = os.listdir(model_dir)
        print("📂 目录内容:", files)
        
        # >>> 步骤2: 自动寻找权重文件 <<<
        model_path = None
        # 优先级：先找 safetensors (加载快)，再找 pt/bin
        for ext in [".safetensors", ".pt", ".pth", ".bin"]:
            for f in files:
                if f.endswith(ext):
                    model_path = os.path.join(model_dir, f)
                    break
            if model_path: break
        
        if not model_path:
            print("❌ 下载目录中未找到模型权重文件。")
            return

        # >>> 步骤3: 加载 State Dict <<<
        print(f"\n>>> 步骤3: 正在加载模型文件: {os.path.basename(model_path)} ...")
        
        state_dict = None
        if model_path.endswith(".safetensors"):
            # 如果是 safetensors 格式
            state_dict = load_safetensors(model_path)
        else:
            # 如果是 PyTorch 格式
            checkpoint = torch.load(model_path, map_location="cpu")
            # 处理可能的嵌套 (有些模型包在 'state_dict' 键里)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint

        # >>> 步骤4: 打印 Keys <<<
        print(f"✅ 模型加载成功！共包含 {len(state_dict)} 个参数键。")
        print("-" * 50)
        print("前 20 个 Key 如下 (供检查):")
        for i, key in enumerate(list(state_dict.keys())):
            print(f"  {i+1}. {key}  |  Shape: {state_dict[key].shape}")
        print("..." + "\n" + "-" * 50)

    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        if "Repository Not Found" in str(e) or "404" in str(e):
            print("提示: 请确认 'qihoo360/fg-clip-base' 仓库是否存在。官方可能主要维护 'fg-clip-large'。")

if __name__ == "__main__":
    dload_and_inspect()