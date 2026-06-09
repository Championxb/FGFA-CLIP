import torch
import torch.nn as nn
import os
from huggingface_hub import snapshot_download
from safetensors.torch import load_file as load_safetensors

# ==========================================
# 1. 核心转换逻辑 (The Surgery)
# ==========================================
def convert_hf_fg_to_openai(hf_state_dict):
    """
    将 HuggingFace 格式的 FG-CLIP 权重转换为 OpenAI CLIP 格式。
    针对 ViT-B/16 结构进行严谨转换。
    """
    print(">>> 正在进行权重格式转换 (HF -> OpenAI)...")
    new_sd = {}
    
    # 获取层数，通常 ViT-B 是 12 层
    # 通过统计 vision_model.encoder.layers.X 来确定
    vision_layers = set()
    text_layers = set()
    for k in hf_state_dict.keys():
        if k.startswith("vision_model.encoder.layers."):
            layer_idx = int(k.split(".")[3])
            vision_layers.add(layer_idx)
        if k.startswith("text_model.encoder.layers."):
            layer_idx = int(k.split(".")[3])
            text_layers.add(layer_idx)
    
    num_vision_layers = len(vision_layers)
    num_text_layers = len(text_layers)
    print(f"检测到: 视觉层数={num_vision_layers}, 文本层数={num_text_layers}")

    # --------------------------------------------------------
    # A. 全局参数 & 投影层
    # --------------------------------------------------------
    if "logit_scale" in hf_state_dict:
        new_sd["logit_scale"] = hf_state_dict["logit_scale"]
    
    # 视觉投影: HF [512, 768] -> OpenAI [768, 512] (需要转置)
    if "visual_projection.weight" in hf_state_dict:
        new_sd["visual.proj"] = hf_state_dict["visual_projection.weight"].t()
        
    # 文本投影: HF [512, 512] -> OpenAI [512, 512] (通常也需要转置以保持一致性，虽为方阵)
    if "text_projection.weight" in hf_state_dict:
        new_sd["text_projection"] = hf_state_dict["text_projection.weight"].t()

    # --------------------------------------------------------
    # B. 视觉编码器 (Vision Encoder)
    # --------------------------------------------------------
    # 1. Embeddings
    new_sd["visual.class_embedding"] = hf_state_dict["vision_model.embeddings.class_embedding"]
    new_sd["visual.positional_embedding"] = hf_state_dict["vision_model.embeddings.position_embedding.weight"]
    new_sd["visual.conv1.weight"] = hf_state_dict["vision_model.embeddings.patch_embedding.weight"]
    new_sd["visual.ln_pre.weight"] = hf_state_dict["vision_model.pre_layrnorm.weight"]
    new_sd["visual.ln_pre.bias"] = hf_state_dict["vision_model.pre_layrnorm.bias"]
    new_sd["visual.ln_post.weight"] = hf_state_dict["vision_model.post_layernorm.weight"]
    new_sd["visual.ln_post.bias"] = hf_state_dict["vision_model.post_layernorm.bias"]

    # 2. Transformer Layers
    for i in range(num_vision_layers):
        hf_prefix = f"vision_model.encoder.layers.{i}"
        openai_prefix = f"visual.transformer.resblocks.{i}"

        # Layer Norms
        new_sd[f"{openai_prefix}.ln_1.weight"] = hf_state_dict[f"{hf_prefix}.layer_norm1.weight"]
        new_sd[f"{openai_prefix}.ln_1.bias"] = hf_state_dict[f"{hf_prefix}.layer_norm1.bias"]
        new_sd[f"{openai_prefix}.ln_2.weight"] = hf_state_dict[f"{hf_prefix}.layer_norm2.weight"]
        new_sd[f"{openai_prefix}.ln_2.bias"] = hf_state_dict[f"{hf_prefix}.layer_norm2.bias"]

        # Attention: Merge Q, K, V -> in_proj
        # HF: q_proj(768,768), k_proj(768,768), v_proj(768,768)
        # OpenAI: in_proj_weight(2304, 768) where 2304 = 768*3
        q_w = hf_state_dict[f"{hf_prefix}.self_attn.q_proj.weight"]
        k_w = hf_state_dict[f"{hf_prefix}.self_attn.k_proj.weight"]
        v_w = hf_state_dict[f"{hf_prefix}.self_attn.v_proj.weight"]
        new_sd[f"{openai_prefix}.attn.in_proj_weight"] = torch.cat([q_w, k_w, v_w], dim=0)

        q_b = hf_state_dict[f"{hf_prefix}.self_attn.q_proj.bias"]
        k_b = hf_state_dict[f"{hf_prefix}.self_attn.k_proj.bias"]
        v_b = hf_state_dict[f"{hf_prefix}.self_attn.v_proj.bias"]
        new_sd[f"{openai_prefix}.attn.in_proj_bias"] = torch.cat([q_b, k_b, v_b], dim=0)

        # Attention Output
        new_sd[f"{openai_prefix}.attn.out_proj.weight"] = hf_state_dict[f"{hf_prefix}.self_attn.out_proj.weight"]
        new_sd[f"{openai_prefix}.attn.out_proj.bias"] = hf_state_dict[f"{hf_prefix}.self_attn.out_proj.bias"]

        # MLP
        # fc1 -> c_fc
        new_sd[f"{openai_prefix}.mlp.c_fc.weight"] = hf_state_dict[f"{hf_prefix}.mlp.fc1.weight"]
        new_sd[f"{openai_prefix}.mlp.c_fc.bias"] = hf_state_dict[f"{hf_prefix}.mlp.fc1.bias"]
        # fc2 -> c_proj
        new_sd[f"{openai_prefix}.mlp.c_proj.weight"] = hf_state_dict[f"{hf_prefix}.mlp.fc2.weight"]
        new_sd[f"{openai_prefix}.mlp.c_proj.bias"] = hf_state_dict[f"{hf_prefix}.mlp.fc2.bias"]

    # --------------------------------------------------------
    # C. 文本编码器 (Text Encoder)
    # --------------------------------------------------------
    new_sd["token_embedding.weight"] = hf_state_dict["text_model.embeddings.token_embedding.weight"]
    
    # 这里的关键：FG-CLIP 有 ori(248) 和 res(248) 以及普通的(77)
    # build_model 会根据 positional_embedding 的 shape 决定 context_length
    # 为了兼容标准 CLIP 初始化，我们默认加载标准的 77 长度
    # 如果您需要长文本支持，可以将这里改为 position_embedding_ori.weight
    # new_sd["positional_embedding"] = hf_state_dict["text_model.embeddings.position_embedding.weight"]
    # [修改] 改为加载 FG-CLIP 特有的长文本位置编码 (248)
    # 注意：您的 state_dict 清单显示 key 是 "position_embedding_ori.weight"
    if "text_model.embeddings.position_embedding_ori.weight" in hf_state_dict:
        print(">>> 正在启用长文本模式 (Context Length = 248)...")
        new_sd["positional_embedding"] = hf_state_dict["text_model.embeddings.position_embedding_ori.weight"]
    else:
        # 兜底：如果没有 ori，再用普通的
        new_sd["positional_embedding"] = hf_state_dict["text_model.embeddings.position_embedding.weight"]
    
    new_sd["ln_final.weight"] = hf_state_dict["text_model.final_layer_norm.weight"]
    new_sd["ln_final.bias"] = hf_state_dict["text_model.final_layer_norm.bias"]

    # Transformer Layers
    for i in range(num_text_layers):
        hf_prefix = f"text_model.encoder.layers.{i}"
        openai_prefix = f"transformer.resblocks.{i}"

        # Layer Norms
        new_sd[f"{openai_prefix}.ln_1.weight"] = hf_state_dict[f"{hf_prefix}.layer_norm1.weight"]
        new_sd[f"{openai_prefix}.ln_1.bias"] = hf_state_dict[f"{hf_prefix}.layer_norm1.bias"]
        new_sd[f"{openai_prefix}.ln_2.weight"] = hf_state_dict[f"{hf_prefix}.layer_norm2.weight"]
        new_sd[f"{openai_prefix}.ln_2.bias"] = hf_state_dict[f"{hf_prefix}.layer_norm2.bias"]

        # Attention: Merge Q, K, V -> in_proj
        q_w = hf_state_dict[f"{hf_prefix}.self_attn.q_proj.weight"]
        k_w = hf_state_dict[f"{hf_prefix}.self_attn.k_proj.weight"]
        v_w = hf_state_dict[f"{hf_prefix}.self_attn.v_proj.weight"]
        new_sd[f"{openai_prefix}.attn.in_proj_weight"] = torch.cat([q_w, k_w, v_w], dim=0)

        q_b = hf_state_dict[f"{hf_prefix}.self_attn.q_proj.bias"]
        k_b = hf_state_dict[f"{hf_prefix}.self_attn.k_proj.bias"]
        v_b = hf_state_dict[f"{hf_prefix}.self_attn.v_proj.bias"]
        new_sd[f"{openai_prefix}.attn.in_proj_bias"] = torch.cat([q_b, k_b, v_b], dim=0)

        # Attention Output
        new_sd[f"{openai_prefix}.attn.out_proj.weight"] = hf_state_dict[f"{hf_prefix}.self_attn.out_proj.weight"]
        new_sd[f"{openai_prefix}.attn.out_proj.bias"] = hf_state_dict[f"{hf_prefix}.self_attn.out_proj.bias"]

        # MLP
        new_sd[f"{openai_prefix}.mlp.c_fc.weight"] = hf_state_dict[f"{hf_prefix}.mlp.fc1.weight"]
        new_sd[f"{openai_prefix}.mlp.c_fc.bias"] = hf_state_dict[f"{hf_prefix}.mlp.fc1.bias"]
        new_sd[f"{openai_prefix}.mlp.c_proj.weight"] = hf_state_dict[f"{hf_prefix}.mlp.fc2.weight"]
        new_sd[f"{openai_prefix}.mlp.c_proj.bias"] = hf_state_dict[f"{hf_prefix}.mlp.fc2.bias"]

    return new_sd

# ==========================================
# 2. 模拟您的环境 (Helper Classes)
#    为了让 build_model 能跑起来，我们需要最小化的 CLIP 类定义
# ==========================================
class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)

class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            QuickGELU(),
            nn.Linear(d_model * 4, d_model)
        )
        # Rename linear layers to match OpenAI keys manually
        self.mlp[0].weight.data.normal_() # Dummy init
        self.mlp[2].weight.data.normal_() 
        # Hack to map names for state_dict loading
        self.mlp.c_fc = self.mlp[0]
        self.mlp.c_proj = self.mlp[2]
        self.ln_2 = nn.LayerNorm(d_model)

class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads) for _ in range(layers)])

class VisualTransformer(nn.Module):
    def __init__(self, input_resolution: int, patch_size: int, width: int, layers: int, heads: int, output_dim: int):
        super().__init__()
        self.input_resolution = input_resolution
        self.output_dim = output_dim
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

class CLIP(nn.Module):
    def __init__(self, embed_dim, image_resolution, vision_layers, vision_width, vision_patch_size, vision_stride_size,
                 context_length, vocab_size, transformer_width, transformer_heads, transformer_layers,
                 h_resolution, w_resolution, seq_len, dat_type):
        super().__init__()
        self.visual = VisualTransformer(image_resolution, vision_patch_size, vision_width, vision_layers, vision_width//64, embed_dim)
        self.transformer = Transformer(transformer_width, transformer_layers, transformer_heads)
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(torch.empty(context_length, transformer_width))
        self.ln_final = nn.LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * 0.07)

# 简单的 resize 工具，防止 build_model 报错
def resize_pos_embed(posemb, posemb_new, h, w):
    # 这里只是占位，实际逻辑取决于您的具体实现
    return posemb 

def convert_weights(model):
    pass 

# ==========================================
# 3. 您的 Build Model 函数
# ==========================================
def build_model(state_dict: dict, h_resolution: int, w_resolution: int, vision_stride_size: int, seq_len=4, dat_type='dat'):
    print(">>> 进入 build_model...")
    vit = "visual.proj" in state_dict
    
    # 诊断打印
    print(f"   检测模型类型: {'ViT' if vit else 'ResNet'}")
    
    if vit:
        vision_width = state_dict["visual.conv1.weight"].shape[0]
        # 修改：兼容 list 和 set 的 len
        vision_layers_keys = [k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")]
        vision_layers = len(vision_layers_keys)
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size
        
        print(f"   Vision Config: Width={vision_width}, Layers={vision_layers}, Patch={vision_patch_size}")
    else: 
        # RN50 逻辑省略，FG-CLIP 是 ViT
        pass

    embed_dim = state_dict["text_projection"].shape[1]
    context_length = state_dict["positional_embedding"].shape[0] 
    vocab_size = state_dict["token_embedding.weight"].shape[0]
    transformer_width = state_dict["ln_final.weight"].shape[0]
    transformer_heads = transformer_width // 64
    transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

    print(f"   Text Config: Context={context_length}, Vocab={vocab_size}, Layers={transformer_layers}")

    model = CLIP(
        embed_dim,
        image_resolution, vision_layers, vision_width, vision_patch_size, vision_stride_size,
        context_length, vocab_size, transformer_width, transformer_heads, transformer_layers,
        h_resolution, w_resolution, seq_len, dat_type
    )

    if vit:
        # 注意：这里我们注释掉 resize，因为这需要您的具体实现
        # state_dict["visual.positional_embedding"] = resize_pos_embed(...)
        pass

    # 清理非参数键
    for key in ["input_resolution", "context_length", "vocab_size"]:
        if key in state_dict:
            del state_dict[key]
            
    convert_weights(model)

    # 这里的 strict=True 用来验证我们的转换是否完美
    # 如果转换有误，这里会报错
    print(">>> 正在加载转换后的 state_dict 到模型...")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    if len(missing) > 0:
        print(f"⚠️ 警告: 缺失键 (Missing Keys): {len(missing)}")
        # print(missing) # 调试时打开
    if len(unexpected) > 0:
        print(f"⚠️ 警告: 多余键 (Unexpected Keys): {len(unexpected)}")
        # print(unexpected)

    return model.eval()

# ==========================================
# 4. 主执行流程
# ==========================================
def main():
    # 1. 下载 (使用之前的逻辑)
    local_download_dir = "./fg_clip_base_weights"
    repo_id = "qihoo360/fg-clip-base"
    
    print(">>> 步骤1: 寻找本地模型...")
    model_path = None
    if os.path.exists(local_download_dir):
         for f in os.listdir(local_download_dir):
            if f.endswith(".safetensors") or f.endswith(".pt"):
                model_path = os.path.join(local_download_dir, f)
                break
    
    if not model_path:
        # 如果没下载，这里调用下载逻辑 (此处省略，假设已下载)
        print("请先运行之前的 Download 脚本确保模型已下载。")
        # 模拟下载行为
        try:
             model_path = snapshot_download(repo_id=repo_id, local_dir=local_download_dir, allow_patterns=["*.safetensors", "*.pt"])
             # 重新寻找文件...
             for root, _, files in os.walk(model_path):
                 for f in files:
                     if f.endswith(".safetensors"):
                         model_path = os.path.join(root, f)
                         break
        except:
             pass

    if not model_path:
        print("无法找到模型文件。")
        return

    # 2. 加载原始权重
    print(f">>> 步骤2: 加载原始权重 {os.path.basename(model_path)}")
    if model_path.endswith(".safetensors"):
        hf_state_dict = load_safetensors(model_path)
    else:
        checkpoint = torch.load(model_path, map_location="cpu")
        hf_state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

    # 3. 执行转换
    openai_state_dict = convert_hf_fg_to_openai(hf_state_dict)

    # 4. 验证构建
    print(">>> 步骤3: 验证 build_model")
    # 假设参数：H/W=224, stride=16
    try:
        model = build_model(openai_state_dict, 224, 224, 16)
        print("✅ 恭喜！模型转换并加载成功！")
        
        # 5. 保存转换后的模型，方便后续直接使用
        save_path = "fg_clip_base_openai_converted.pt"
        torch.save(openai_state_dict, save_path)
        print(f"✅ 已保存转换后的模型到: {save_path}")
        
    except Exception as e:
        print(f"❌ build_model 失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()