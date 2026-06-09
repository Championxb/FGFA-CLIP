def check_weight_loading(model):
    print(">>> 正在检查 Image Encoder 权重状态...")
    
    # 1. 检查 Patch Embedding (Conv1)
    # 如果是随机初始化，Kaiming Init 的均值接近 0，标准差约为 sqrt(2/n)
    # 如果是预训练权重，通常会有独特的分布
    conv_weight = model.image_encoder.conv1.weight.data
    print(f"Conv1 Weight Mean: {conv_weight.mean().item():.6f}, Std: {conv_weight.std().item():.6f}")
    
    # 2. 检查最后一层 Transformer 的权重
    # 如果这里全是随机噪声，说明前面都白做了
    try:
        # 尝试访问最后一层，具体名称取决于你的结构，参考你的日志
        last_layer = model.image_encoder.transformer.resblocks[-1].attn.out_proj.weight.data
        print(f"Last Layer Attn Weight Mean: {last_layer.mean().item():.6f}, Std: {last_layer.std().item():.6f}")
    except:
        print("无法访问最后一层，跳过...")

    # 3. 验证 Logit Scale (虽然我们手动设了 0.07，但看看模型自带的是多少)
    if hasattr(model, 'logit_scale'):
        print(f"Model internal logit_scale: {model.logit_scale.data.exp().item():.4f}")
    
    print(">>> 检查结束")

# 在 make_model 之后调用它
# model = make_model(cfg, ...)
# check_weight_loading(model)