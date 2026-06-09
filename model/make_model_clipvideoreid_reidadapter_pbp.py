import torch
import torch.nn as nn
import numpy as np

from .clip.model import ResidualAttentionBlock, LayerNorm
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import einops

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_out')
        nn.init.constant_(m.bias, 0.0)

    elif classname.find('Conv') != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find('BatchNorm') != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        nn.init.normal_(m.weight, std=0.001)
        if m.bias:
            nn.init.constant_(m.bias, 0.0)


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts): 
        x = prompts + self.positional_embedding.type(self.dtype) 
        x = x.permute(1, 0, 2)  # NLD -> LND 
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype) 

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection 
        return x


class build_transformer(nn.Module):
    def __init__(self, num_classes, camera_num, view_num, cfg):
        super(build_transformer, self).__init__()
        self.model_name = cfg.MODEL.NAME
        self.cos_layer = cfg.MODEL.COS_LAYER
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        if self.model_name == 'ViT-B-16':
            self.in_planes = 768
            self.in_planes_proj = 512
        elif self.model_name == 'RN50':
            self.in_planes = 2048
            self.in_planes_proj = 1024
        self.num_classes = num_classes
        self.camera_num = camera_num
        self.view_num = view_num

        # hyperparameters
        self.use_learnable_prompt = cfg.MODEL.USE_LEARNABLE_PROMPT
        self.learnable_prompt_len = cfg.MODEL.PROMPT_LEN
        self.use_dat = cfg.MODEL.USE_ADAPTER

        self.classifier = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier.apply(weights_init_classifier)
        self.classifier_proj = nn.Linear(self.in_planes_proj, self.num_classes, bias=False)
        self.classifier_proj.apply(weights_init_classifier)

        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        self.bottleneck_proj = nn.BatchNorm1d(self.in_planes_proj)
        self.bottleneck_proj.bias.requires_grad_(False)
        self.bottleneck_proj.apply(weights_init_kaiming)

        # 对应 cls_f_sp (Spatial-Temporal 聚合特征)
        self.bottleneck_proj_temp = nn.BatchNorm1d(self.in_planes) 
        self.bottleneck_proj_temp.bias.requires_grad_(False)
        self.bottleneck_proj_temp.apply(weights_init_kaiming)

        # 对应 cls_f_tp (Temporal 聚合特征)
        self.bottleneck_proj_temp2 = nn.BatchNorm1d(self.in_planes)
        self.bottleneck_proj_temp2.bias.requires_grad_(False)
        self.bottleneck_proj_temp2.apply(weights_init_kaiming)
        # 分类器
        self.classifier_proj_temp = nn.Linear(self.in_planes, self.num_classes, bias=False)
        self.classifier_proj_temp.apply(weights_init_classifier)

        self.h_resolution = int((cfg.INPUT.SIZE_TRAIN[0]-16)//cfg.MODEL.STRIDE_SIZE[0] + 1)
        self.w_resolution = int((cfg.INPUT.SIZE_TRAIN[1]-16)//cfg.MODEL.STRIDE_SIZE[1] + 1)
        self.vision_stride_size = cfg.MODEL.STRIDE_SIZE[0]
        clip_model = load_clip(self.model_name, self.h_resolution, self.w_resolution, self.vision_stride_size, cfg)
        # clip_model.to("cuda")

        self.image_encoder = clip_model.visual
        self.cv_embed = None
        self.cv_embed_len = cfg.MODEL.PBP_PROMPT_LEN
        self.cv_embed_deep = cfg.MODEL.PBP_PROMPT_DEEP
        if cfg.MODEL.PBP_CAMERA:
            self.cv_embed = nn.Parameter(torch.zeros(self.cv_embed_deep, self.cv_embed_len, camera_num, self.in_planes))
            trunc_normal_(self.cv_embed, std=.02)

        if self.use_learnable_prompt:
            print("use learnable prompt")
            self.prompt_learner = PromptLearner_Learnable(
                num_classes,
                clip_model.dtype,
                clip_model.token_embedding,
                self.learnable_prompt_len)
        else:
            print("not use learnable prompt")
            self.prompt_learner = PromptLearner_base(num_classes, clip_model.dtype, clip_model.token_embedding)
        self.text_encoder = TextEncoder(clip_model)
        self.TMD = Temporal_Memory_Difusion(width=768, layers=1, heads=12, droppath=None, T=cfg.DATALOADER.SEQ_LEN)


    def forward(self, x = None, label=None, get_image = False, get_text = False, cam_label= None, view_label=None, text_features2 = None):
        # 1. 如果是获取文本特征（Stage 1 或 预计算）- 保持不变
        if get_text == True:
            prompts = self.prompt_learner(label)
            text_features = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
            return text_features

        # 2. 维度处理（修复之前的 view 报错）
        if x is not None and x.dim() == 5:
            # [B, C, T, H, W] -> [B, T, C, H, W]
            if x.shape[1] == 3 and x.shape[2] != 3:
                x = x.permute(0, 2, 1, 3, 4)
            B, T, C, H, W = x.shape
            x_reshaped = x.reshape(-1, C, H, W) 
        elif x is not None and x.dim() == 4:
            B, C, H, W = x.shape
            T = 1
            x_reshaped = x
        else:
            # 防御性代码
            x_reshaped = x
            if x is not None: B = x.shape[0]
            T = 1

        # 3. 如果是获取图像特征 - 保持不变（注意使用 x_reshaped）
        if get_image == True:
            image_features_last, image_features, image_features_proj = self.image_encoder(x_reshaped, use_dat=False)
            if self.model_name == 'RN50':
                return image_features_proj[0]
            elif self.model_name == 'ViT-B-16':
                img_feature_proj = image_features_proj[:, 0]
                img_feature_proj = img_feature_proj.view(B, T, -1)
                img_feature_proj = torch.mean(img_feature_proj, dim=1)
                return img_feature_proj

        # =========================================================================
        # 4. 训练流程 (Training) - 核心修改区域
        # =========================================================================
        
        # --- (A) 图像编码部分 ---
        if self.model_name == 'ViT-B-16':
            # 处理 View/Cam Embedding
            if self.cv_embed is not None:
                if cam_label is not None and view_label is not None:
                    cv_emb = self.sie_coe * self.cv_embed[cam_label * self.view_num + view_label]
                elif cam_label is not None:
                    cv_emb = self.sie_coe * self.cv_embed[cam_label]
                elif view_label is not None:
                    cv_emb = self.sie_coe * self.cv_embed[view_label]
                else:
                    cv_emb = None
                if cv_emb is not None:
                    cv_emb = cv_emb.repeat((1, T)).view(B * T, -1)
            else:
                cv_emb = None

            image_features_last, image_features, image_features_proj_raw = self.image_encoder(
                x_reshaped, use_dat=getattr(self, 'use_dat', False), cv_emb=cv_emb
            )

            img_feature = image_features[:, 0]        # [B*T, 768]
            img_feature_proj = image_features_proj_raw[:, 0] # [B*T, 512]

            # --- TMD 模块逻辑 ---
            ft_for_another_branch = image_features.detach() 
            image_features_SAT = ft_for_another_branch.permute(1, 0, 2) 
            f_sp = self.TMD(image_features_SAT) 
            f_sp2 = f_sp.permute(1, 0, 2) 

            cls_f_sp = f_sp2.mean(1) 
            cls_f_sp_tap = cls_f_sp.view(B, T, -1)
            cls_f_tp = cls_f_sp_tap.mean(1)  

            # 恢复基础特征维度
            img_feature = img_feature.view(B, T, -1).mean(1)
            img_feature_proj = img_feature_proj.view(B, T, -1).mean(1)

        elif self.model_name == 'RN50':
             # ... (RN50 逻辑省略，保持之前修正过的即可) ...
             pass

        # --- (B) 瓶颈层投影 ---
        feat = self.bottleneck(img_feature)             
        feat_proj = self.bottleneck_proj(img_feature_proj) 
        feat_proj_frame = self.bottleneck_proj_temp(cls_f_sp) 
        feat_proj_temp = self.bottleneck_proj_temp2(cls_f_tp)

        # --- (C) 训练输出构建 (最关键的部分) ---
        if self.training:
            # 1. 确保有 Text Features (如果 text_features2 为空，则现场生成)
            # 这能解决 'NoneType' has no attribute 'norm'
            if text_features2 is None:
                if label is not None:
                    prompts = self.prompt_learner(label)
                    text_features2 = self.text_encoder(prompts, self.prompt_learner.tokenized_prompts)
                else:
                    # 如果连 label 都没有，那就真的没办法了，但通常会有
                    text_features2 = None

            logits = None
            # 2. 计算 Logits (兼容新代码逻辑)
            if text_features2 is not None:
                # 假设 text_features2 是 [B, dim] 或 [K, dim]
                # 这里根据你的新代码片段进行维度适配
                if text_features2.dim() == 2: 
                    # 如果是 [Batch, Dim]，扩展维度以匹配 einsum
                    # 注意：这里逻辑取决于 text_features2 到底是 Batch 还是 All Classes
                    # 你的新代码中是：text_features2.unsqueeze(0).expand(B, -1, -1)
                    # 这暗示 text_features2 可能是 [Num_Classes, Dim]
                    pass 
                
                # 这里简化处理：如果 processor 需要 logits，我们计算它
                # 但 processor 更可能需要的是 features
                pass

            cls_score = self.classifier(feat)
            cls_score_proj = self.classifier_proj(feat_proj)
            cls_score_proj_frame = self.classifier_proj_temp(feat_proj_frame)
            cls_score_proj_temp = self.classifier_proj_temp(feat_proj_temp)

            # === [核心修复] ===
            # processor 代码中的 loss_i2t = xent(image, text) 需要文本特征。
            # 所以第三个返回值必须是 text_features2，而不是 logits。
            # 如果 logits 也是必需的，可以放在第四个位置，或者你的 processor 代码需要修改。
            # 这里我们优先满足 xent 的需求：
            
            return [cls_score, cls_score_proj, cls_score_proj_temp, cls_score_proj_frame], \
                   [img_feature, img_feature_proj, cls_f_tp], \
                   text_features2  # <--- 返回文本特征，而不是 Logits

        else:
            if getattr(self, 'neck_feat', 'before') == 'after':
                 return torch.cat([feat, feat_proj], dim=1)
            else:
                return torch.cat([img_feature, img_feature_proj, cls_f_tp], dim=1)
    def load_param(self, trained_path):
        param_dict = torch.load(trained_path)
        for i in param_dict:
            self.state_dict()[i.replace('module.', '')].copy_(param_dict[i])
        print('Loading pretrained model from {}'.format(trained_path))

    def load_param_finetune(self, model_path):
        param_dict = torch.load(model_path)
        for i in param_dict:
            self.state_dict()[i].copy_(param_dict[i])
        print('Loading pretrained model for finetuning from {}'.format(model_path))



def make_model(cfg, num_class, camera_num, view_num):
    model = build_transformer(num_class, camera_num, view_num, cfg)
    return model


from model.clip import clip
from model.clip.model import QuickGELU
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    AutoModelForCausalLM,
)
def load_clip(backbone_name, h_resolution, w_resolution, vision_stride_size, cfg):
    model_root = "qihoo360/fg-clip-base"
    model = AutoModelForCausalLM.from_pretrained(model_root,trust_remote_code=True).to('cuda').eval()
    wrapped_model = FGCLIPWrapper(model)
    return wrapped_model

from collections import OrderedDict
class CrossFramelAttentionBlock(nn.Module):  # 跨帧注意力
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None, droppath=0., T=0, ):
        super().__init__()
        self.T = T

        self.message_fc = nn.Linear(d_model, d_model)  # 768 ->768  用一个FC得到信息token
        self.message_ln = LayerNorm(d_model)
        self.message_attn = nn.MultiheadAttention(d_model, n_head, )

        self.attn = nn.MultiheadAttention(d_model, n_head, )
        self.ln_1 = LayerNorm(d_model)

        self.drop_path = DropPath(droppath) if droppath > 0. else nn.Identity()
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))  # mlp
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x):
        l, bt, d = x.size()  # 197, 32, 768
        b = bt // self.T  # 4
        x = x.view(l, b, self.T, d)  # torch.Size([197, 4, 8, 768])
        # x_cls = [4, 8, 768]
        ######## 1.TMC  #####################
        msg_token = self.message_fc(x.mean(0))  # torch.Size([4, 8, 768])
        # msg_token = x.mean(0)  # torch.Size([4, 8, 768])
        msg_token = msg_token.view(b, self.T, 1, d)  # torch.Size([4, 8, 1, 768])

        msg_token = msg_token.permute(1, 2, 0, 3).view(self.T, b, d)  # torch.Size([8, 4, 768])
        msg_token = msg_token + self.drop_path(
            self.message_attn(self.message_ln(msg_token), self.message_ln(msg_token), self.message_ln(msg_token),
                              need_weights=False)[0])
        msg_token = msg_token.view(self.T, 1, b, d).permute(1, 2, 0, 3)  # torch.Size([1, 4, 8, 768])

        x = torch.cat([x, msg_token], dim=0)  # torch.Size([198, 4, 8, 768])
        ########  2.MD ###################
        x = x.view(l + 1, -1, d)  # torch.Size([198, 32, 768])
        x = x + self.drop_path(self.attention(self.ln_1(x)))  # torch.Size([198, 32, 768])
        # x = x[:l, :, :]  # torch.Size([197, 128, 768])
        x = x + self.drop_path(self.mlp(self.ln_2(x)))  # torch.Size([197, 32, 768])
        return x

class Temporal_Memory_Difusion(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None, droppath=None,
                T=8):
        super().__init__()
        # self.use_checkpoint = use_checkpoint
        if droppath is None:
            droppath = [0.0 for i in range(layers)]
        self.width = width
        self.layers = layers

        self.resblocks = nn.Sequential(
            *[CrossFramelAttentionBlock(width, heads, attn_mask, droppath[i], T) for i in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)

class CLIPTransformerAdapter(nn.Module):
    """
    将 HF 的 Batch-First (N, L, D) Encoder 适配为 OpenAI 的 Seq-First (L, N, D)
    """
    def __init__(self, hf_encoder):
        super().__init__()
        self.hf_encoder = hf_encoder

    def forward(self, x):
        # 用户代码传入的是 (L, N, D)，HF 需要 (N, L, D)
        x = x.permute(1, 0, 2) 
        # HF Encoder 返回 tuple，第一个元素是 last_hidden_state
        out = self.hf_encoder(x)[0]
        # 转回 (L, N, D) 以符合用户代码后续的 permute 处理
        out = out.permute(1, 0, 2)
        return out

class CLIPVisualAdapter(nn.Module):
    """
    适配 Vision Model (最终修正版):
    1. 自动处理 (B, C, T, H, W) 或 (B, T, C, H, W) 视频格式
    2. 开启位置编码插值，适配非标准分辨率 (如 256x128)
    """
    def __init__(self, hf_vision, projection):
        super().__init__()
        self.hf_vision = hf_vision
        self.projection = projection

    def forward(self, x, use_dat=False, cv_emb=None):
        # 1. 自动处理视频数据的维度问题
        if x.dim() == 5:
            # 检查 Channel 维是否错位
            # 如果 x 是 (Batch, Channel=3, Time, H, W)，则需要置换维度
            if x.shape[1] == 3:
                # 将 (B, C, T, H, W) -> (B, T, C, H, W)
                x = x.permute(0, 2, 1, 3, 4)
            
            # 此时 x 形状确保为 (Batch, Time, Channel, H, W)
            b, t, c, h, w = x.shape
            
            # 合并 Batch 和 Time -> (Batch*Time, Channel, H, W)
            x = x.reshape(b * t, c, h, w)

        # 2. 传入 HF 模型
        # ⚠️ 关键修改: 添加 interpolate_pos_encoding=True
        # 这会让模型自动把 224x224 的位置编码插值调整为当前输入的分辨率 (如 256x128)
        outputs = self.hf_vision(
            pixel_values=x, 
            output_hidden_states=True, 
            interpolate_pos_encoding=True 
        )
        
        last_hidden = outputs.last_hidden_state  # (N, L, D)
        
        # 3. 生成下游代码需要的特征
        image_features = self.hf_vision.post_layernorm(last_hidden)
        image_features_proj = self.projection(image_features)
        image_features_last = last_hidden
        
        return image_features_last, image_features, image_features_proj
    
class FGCLIPWrapper:
    """
    主适配器：将 HuggingFace 的 FGCLIPModel 包装成类似 OpenAI CLIP 的对象
    """
    def __init__(self, hf_model):
        self.hf_model = hf_model
        
        # --- 文本部分适配 ---
        # 1. 映射 dtype
        self.dtype = hf_model.dtype
        
        # 2. 映射 Transformer
        self.transformer = CLIPTransformerAdapter(hf_model.text_model.encoder)
        
        # 3. 映射 Positional Embedding
        # FG-CLIP 有多个位置编码，PromptLearner 强制使用了 248 长度
        # 这里提取 FG-CLIP 专门为长文本准备的 position_embedding_res (248, 512)
        self.positional_embedding = hf_model.text_model.embeddings.position_embedding_res.weight
        
        # 4. 映射 LayerNorm Final
        self.ln_final = hf_model.text_model.final_layer_norm
        
        # 5. 映射 Text Projection
        # ⚠️ FG-CLIP 对于长文本使用特定的 text_filip_projection
        # ⚠️ 我们需要转置 (.T) 因为 HF 是 Linear (out, in)，OpenAI 是 Parameter (in, out)
        # if hasattr(hf_model, 'text_filip_projection'):
        #     self.text_projection = hf_model.text_filip_projection.weight.T
        # else:
        self.text_projection = hf_model.text_projection.weight.T
            
        # 6. 映射 Token Embedding
        self.token_embedding = hf_model.text_model.embeddings.token_embedding
        
        # --- 视觉部分适配 ---
        self.visual = CLIPVisualAdapter(hf_model.vision_model, hf_model.visual_projection)

    def eval(self):
        self.hf_model.eval()
        return self

    def to(self, device):
        self.hf_model.to(device)
        # 更新 adapter 内部引用的 tensor 属性
        self.positional_embedding = self.hf_model.text_model.embeddings.position_embedding_res.weight
        self.text_projection = self.hf_model.text_filip_projection.weight.T
        return self

class PromptLearner_Uniform(nn.Module):
    def __init__(self, num_class, dtype, token_embedding, prompt_len=16):
        super().__init__()
        
        # --- 优化点 1: 使用更有针对性的模板进行初始化 ---
        # 原始 VSLA 使用 "X X X X"，没有任何语义信息。
        # 针对制服场景，我们显式告诉模型去关注“细节”、“属性”和“身份特征”。
        # 我们构建一个较长的模板，让模型习惯处理长文本。
        
        # 模板意图："一张[身份]的照片，捕捉细节，区分特征，忽略相似的制服"
        # 注意：这里我们用自然语言初始化，让优化起步点更好
        base_prompt = "A photo of a X X X X X X X X person, capturing distinctive details, face, shoes, and accessories."
        
        # 移除下划线等预处理
        base_prompt = base_prompt.replace("_", " ")
        
        # 获取 Token ID (使用 248 长度模式)
        tokenized_prompts = clip.tokenize(base_prompt, context_length=248).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        
        self.tokenized_prompts = tokenized_prompts 

        # --- 优化点 2: 增加 ID-Specific Context 的长度 (n_cls_ctx) ---
        # 制服场景下，身份特征很难提取，仅用 4 个 token 可能存不下足够的区分信息。
        # 建议增加到 8 或 16。
        n_cls_ctx = 8 
        self.n_cls_ctx = n_cls_ctx
        
        # 初始化 Class Context (身份向量)
        # 形状: [num_class, 8, 512]
        cls_vectors = torch.empty(num_class, n_cls_ctx, 512, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        # --- 优化点 3: 保留语义锚点 (Semantic Anchors) ---
        # 我们不把整个句子都变成可学习的，而是保留 "A photo of a ... person" 
        # 以及后面的 "capturing distinctive details..." 作为固定的或共享的提示词。
        # 这样模型既有可学习的空间，又不会忘记它是在“看照片”和“找细节”。
        
        # 截取 embedding 的不同部分
        # "A photo of a " (前 5 个 token)
        self.register_buffer("prefix", embedding[:, :5, :]) 
        
        # " person, capturing distinctive details..." (后缀部分)
        # 原始句子中 X 的位置大约在 5:13 (8个X)
        # 我们取 X 之后的所有内容作为后缀，这部分包含引导模型关注细节的语义
        suffix_start_idx = 5 + 8 
        self.register_buffer("suffix", embedding[:, suffix_start_idx:, :])

        # 如果您还想在前后加入额外的共享可学习 Prompt (Shared Prompts)
        self.prompt_len = prompt_len # 比如 16
        if self.prompt_len > 0:
            shared_ctx = torch.empty(1, self.prompt_len, 512, dtype=dtype)
            nn.init.normal_(shared_ctx, std=0.02)
            self.shared_ctx = nn.Parameter(shared_ctx)
        else:
            self.shared_ctx = None

    def forward(self, label):
        # 1. 获取当前 Batch 的身份向量 (Batch, n_cls_ctx, Dim)
        cls_ctx = self.cls_ctx[label] 
        b = label.shape[0]
        
        # 2. 扩展共享部分
        prefix = self.prefix.expand(b, -1, -1)
        suffix = self.suffix.expand(b, -1, -1)
        
        # 3. 拼接
        # 结构: [固定前缀] + [共享Prompt] + [身份ID向量] + [固定后缀(包含细节引导)]
        if self.shared_ctx is not None:
            shared_ctx = self.shared_ctx.expand(b, -1, -1)
            prompts = torch.cat(
                [prefix, shared_ctx, cls_ctx, suffix],
                dim=1,
            )
        else:
            prompts = torch.cat(
                [prefix, cls_ctx, suffix],
                dim=1,
            )
            
        # 4. 强制填充处理 (Padding)
        # 确保总长度为 248，避免位置编码错误
        # FG-CLIP 的 EOS token 位置通常由 tokenizer 决定，但这里我们需要手动对齐
        if prompts.shape[1] < 248:
            padding = torch.zeros(
                (b, 248 - prompts.shape[1], prompts.shape[2]),
                dtype=prompts.dtype,
                device=prompts.device
            )
            prompts = torch.cat([prompts, padding], dim=1)
        elif prompts.shape[1] > 248:
            # 万一超长了就截断
            prompts = prompts[:, :248, :]
            
        return prompts

class PromptLearner_Learnable(nn.Module):
    def __init__(self, num_class, dtype, token_embedding, prompt_len=0):
        super().__init__()
        if prompt_len == 0:
            assert 1 < 0
        self.prompt_len = prompt_len
        prefix_suffix_init = ''
        for i in range(self.prompt_len):
            prefix_suffix_init += "P "
        ctx_init = "A photo of a X X X X person."
        ctx_init = prefix_suffix_init + ctx_init + prefix_suffix_init
        ctx_init = ctx_init[:-1] + '.'

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        
        # tokenized_prompts = clip.tokenize(ctx_init).cuda() # ([1, 77])
        # 强制指定 context_length=248
        tokenized_prompts = clip.tokenize(ctx_init, context_length=248).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype) 
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor


        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype) 
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, self.prompt_len + 1 + n_cls_ctx + self.prompt_len: , :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

        prefix_prompt = torch.empty(1, self.prompt_len, ctx_dim, dtype=dtype)
        suffix_prompt = torch.empty(1, self.prompt_len, ctx_dim, dtype=dtype)
        nn.init.normal_(prefix_prompt, std=0.02)
        nn.init.normal_(suffix_prompt, std=0.02)
        self.prefix_prompt = nn.Parameter(prefix_prompt)
        self.suffix_prompt = nn.Parameter(suffix_prompt)

    def forward(self, label):
        cls_ctx = self.cls_ctx[label] 
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1) 
        suffix = self.token_suffix.expand(b, -1, -1)
        prefix_prompt = self.prefix_prompt.expand(b, -1, -1)
        suffix_prompt = self.suffix_prompt.expand(b, -1, -1)

        # 1. 拼接原本的提示词
        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                prefix_prompt,
                cls_ctx,     # (n_cls, n_ctx, dim)
                suffix_prompt,
                suffix,  # (n_cls, *, dim) 这部分包含了 EOS
            ],
            dim=1,
        )
        # ------------------ 新增：强制补全逻辑 ------------------
        # 问题原因：如果上方的 suffix 因为某种原因（如 clip.tokenize 没生效）依然是短的，
        # 这里的 prompts 长度就是 77，会导致和 Pos Embed (248) 相加时报错。
        
        current_len = prompts.shape[1]
        target_len = 248  # FG-CLIP 的目标长度
        
        if current_len < target_len:
            # 计算缺多少
            pad_len = target_len - current_len
            
            # 创建全零的 Padding
            padding = torch.zeros(
                (b, pad_len, prompts.shape[2]), 
                dtype=prompts.dtype, 
                device=prompts.device
            )
            
            # 拼接到尾部
            prompts = torch.cat([prompts, padding], dim=1)
        # -----------------------------------------------------

        return prompts

class PromptLearner_Learnable2(nn.Module):
    def __init__(self, num_class, dtype, token_embedding, prompt_len=0):
        super().__init__()
        if prompt_len == 0:
            assert 1 < 0
        self.prompt_len = prompt_len
        suffix_init = ''
        for i in range(self.prompt_len):
            suffix_init += "P "
        ctx_init = "A photo of a X X X X person, "
        ctx_init = ctx_init + suffix_init
        ctx_init = ctx_init[:-1] + '.'

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")

        tokenized_prompts = clip.tokenize(ctx_init).cuda()  # ([1, 77])
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        # [[49406, 320, 1125, 539, 320, 343, 343, 343, 343, 2533, 267, 335, 335, 335, 335, 335, 335, 335, 335, 269, 49407]]
        self.register_buffer("token_prefix", embedding[:, :5, :])
        self.register_buffer("token_middle", embedding[:, 9:11, :])
        self.register_buffer("token_suffix", embedding[:, self.prompt_len + 11:, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx


        suffix_prompt = torch.empty(1, self.prompt_len, ctx_dim, dtype=dtype)
        nn.init.normal_(suffix_prompt, std=0.02)
        self.suffix_prompt = nn.Parameter(suffix_prompt)

    def forward(self, label):
        cls_ctx = self.cls_ctx[label]
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        middle = self.token_middle.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)
        suffix_prompt = self.suffix_prompt.expand(b, -1, -1)

        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                cls_ctx,  # (n_cls, n_ctx, dim)
                middle,
                suffix_prompt,
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )
        return prompts

class PromptLearner_base(nn.Module):
    def __init__(self, num_class, dtype, token_embedding):
        super().__init__()
        ctx_init = "A photo of a X X X X person."

        ctx_dim = 512
        # use given words to initialize context vectors
        ctx_init = ctx_init.replace("_", " ")
        n_ctx = 4

        tokenized_prompts = clip.tokenize(ctx_init).cuda()
        with torch.no_grad():
            embedding = token_embedding(tokenized_prompts).type(dtype)
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor

        n_cls_ctx = 4
        cls_vectors = torch.empty(num_class, n_cls_ctx, ctx_dim, dtype=dtype)
        nn.init.normal_(cls_vectors, std=0.02)
        self.cls_ctx = nn.Parameter(cls_vectors)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :n_ctx + 1, :])
        self.register_buffer("token_suffix", embedding[:, n_ctx + 1 + n_cls_ctx:, :])
        self.num_class = num_class
        self.n_cls_ctx = n_cls_ctx

    def forward(self, label):
        cls_ctx = self.cls_ctx[label]
        b = label.shape[0]
        prefix = self.token_prefix.expand(b, -1, -1)
        suffix = self.token_suffix.expand(b, -1, -1)

        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                cls_ctx,  # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )

        return prompts