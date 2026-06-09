import torch

# 修改为您实际转换后的文件路径
pt_path = "fg_clip_base_openai_style.pt" 
state_dict = torch.load(pt_path)

# 统计 visual.transformer.resblocks 的层数
visual_layers = set()
for key in state_dict.keys():
    if "visual.transformer.resblocks." in key:
        # key 格式通常是: visual.transformer.resblocks.0.attn.in_proj_weight
        layer_idx = key.split("visual.transformer.resblocks.")[1].split(".")[0]
        visual_layers.add(int(layer_idx))

print(f"Visual Transformer Layers found: {sorted(list(visual_layers))}")
print(f"Total Count: {len(visual_layers)}")