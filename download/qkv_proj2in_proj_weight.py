import torch

# 1. 加载文件
input_path = "fg_clip_base_openai_style.pt"
output_path = "fg_clip_base_openai_style_final.pt"

print(f"正在加载: {input_path}")
state_dict = torch.load(input_path)

# --- 调试：打印一下第0层的所有Key，看看它到底叫什么 ---
print("\n[诊断] 第0层包含 'proj' 的 Key 如下:")
found_keys = [k for k in state_dict.keys() if "visual.transformer.resblocks.0" in k and "proj" in k]
for k in found_keys:
    print(f"  {k}")
print("-" * 30)

# 2. 定义更加鲁棒的合并函数
def merge_qkv(prefix, layers, state_dict):
    success_count = 0
    for i in range(layers):
        # 动态寻找 key：不管前缀是 attn 还是 self_attn
        # 我们构建两个候选，看哪个在字典里
        candidates = ["attn", "self_attn"]
        
        found_prefix = None
        for cand in candidates:
            # 测试 q_proj 是否存在
            test_key = f"{prefix}.{i}.{cand}.q_proj.weight"
            if test_key in state_dict:
                found_prefix = cand
                break
        
        if found_prefix is None:
            # 如果都没找到，可能已经合并过了（叫 in_proj_weight）
            if f"{prefix}.{i}.attn.in_proj_weight" in state_dict:
                print(f"  Layer {i}: 已经是 in_proj_weight，无需合并")
                success_count += 1
            else:
                print(f"  Layer {i}: ⚠️ 未找到 q_proj (请检查上方诊断信息)")
            continue

        # 确定了前缀（比如 'self_attn'），开始提取
        base = f"{prefix}.{i}.{found_prefix}"
        
        try:
            q_w = state_dict.pop(f"{base}.q_proj.weight")
            k_w = state_dict.pop(f"{base}.k_proj.weight")
            v_w = state_dict.pop(f"{base}.v_proj.weight")
            
            # 合并权重
            in_proj_weight = torch.cat([q_w, k_w, v_w], dim=0)
            
            # 【重要】存回去的时候，必须用 OpenAI 标准名字 'attn.in_proj_weight'
            # 这样 build_model 里的 .endswith("attn.in_proj_weight") 才能识别到！
            target_key_base = f"{prefix}.{i}.attn"
            state_dict[f"{target_key_base}.in_proj_weight"] = in_proj_weight
            
            # 处理 Bias
            if f"{base}.q_proj.bias" in state_dict:
                q_b = state_dict.pop(f"{base}.q_proj.bias")
                k_b = state_dict.pop(f"{base}.k_proj.bias")
                v_b = state_dict.pop(f"{base}.v_proj.bias")
                in_proj_bias = torch.cat([q_b, k_b, v_b], dim=0)
                state_dict[f"{target_key_base}.in_proj_bias"] = in_proj_bias
                
            print(f"  Layer {i}: 合并成功 ({found_prefix} -> attn.in_proj_weight)")
            success_count += 1
            
        except KeyError as e:
            print(f"  Layer {i}: 合并失败，缺少 Key: {e}")

    return success_count

# 3. 执行合并
print("\n开始修复 Visual Encoder...")
v_count = merge_qkv("visual.transformer.resblocks", 12, state_dict)

print("\n开始修复 Text Encoder...")
t_count = merge_qkv("transformer.resblocks", 12, state_dict)

# 4. 保存
if v_count == 12:
    print(f"\n成功修复了所有 Visual 层！保存到: {output_path}")
    torch.save(state_dict, output_path)
    print("下一步：请修改 load_clip_to_cpu 加载这个 _final.pt 文件")
else:
    print("\n警告：Visual 层没有全部修复，请检查输出日志！")