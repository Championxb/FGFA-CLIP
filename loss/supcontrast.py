"""
Author: Yonglong Tian (yonglong@mit.edu)
Date: May 07, 2020
Modified for ReID training optimization
"""
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F  # 添加这行

class SupConLoss(nn.Module):
    def __init__(self, device, temperature=0.07): # [修改] 默认改为 0.07
        super(SupConLoss, self).__init__()
        self.device = device
        self.temperature = temperature

    def forward(self, text_features, image_features, t_label, i_targets): 
        # [新增] 关键修正：在计算点积之前，必须对特征进行 L2 归一化！
        # 否则 Temperature Scaling 可能会导致数值溢出或无效。
        text_features = F.normalize(text_features, dim=1)
        image_features = F.normalize(image_features, dim=1)

        batch_size = text_features.shape[0] 
        batch_size_N = image_features.shape[0] 
        
        # 计算 Mask (处理同一个 ID 的多个样本)
        mask = torch.eq(t_label.unsqueeze(1).expand(batch_size, batch_size_N), \
            i_targets.unsqueeze(0).expand(batch_size, batch_size_N)).float().to(self.device) 

        # 计算 Logits
        # [逻辑] (N, D) * (M, D)^T = (N, M) -> 范围 [-1, 1]
        # 除以 0.07 相当于乘以 14.3，拉大正负样本差距
        logits = torch.div(torch.matmul(text_features, image_features.T), self.temperature)
        
        # for numerical stability
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach() 
        
        exp_logits = torch.exp(logits) 
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True)) 
        
        # 避免除以 0 的情况（虽然在 ReID 采样器下很少见，但为了稳健）
        mask_sum = mask.sum(1)
        mask_sum[mask_sum == 0] = 1.0 
        
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_sum 
        loss = - mean_log_prob_pos.mean()

        return loss