import torch
import torch.nn as nn
import torch.nn.functional as F

def InfonceLoss(out_1, out_2, temperature, region_index=None):
    """
    InfoNCE Loss with support for False Negative Masking.
    out_1: UAV features (B, D)
    out_2: Sat features (B, D)
    """
    if out_1.dim() > 2:
        out_1 = F.adaptive_avg_pool1d(out_1.permute(0, 2, 1), 1).squeeze(-1)
    if out_2.dim() > 2:
        out_2 = F.adaptive_avg_pool1d(out_2.permute(0, 2, 1), 1).squeeze(-1)
    
    out_1 = F.normalize(out_1, p=2, dim=-1)
    out_2 = F.normalize(out_2, p=2, dim=-1)
    
    batch_size = out_1.shape[0]
    

    
    sim_matrix = torch.matmul(out_1, out_2.T) / temperature # (B, B)
    sim_exp = torch.exp(sim_matrix)
    
    pos_sim = torch.diag(sim_exp) # (B,)
    

    if region_index is not None:
        label_mask = region_index.unsqueeze(0) == region_index.unsqueeze(1) # (B, B)
        
        eye_mask = torch.eye(batch_size, device=out_1.device).bool()
        
        false_neg_mask = label_mask & (~eye_mask)
        
        sim_exp_masked = sim_exp.clone()
        sim_exp_masked[false_neg_mask] = 0.0
        
        denominator = sim_exp_masked.sum(dim=1) # (B,)
    else:
        denominator = sim_exp.sum(dim=1)
        
    loss = -torch.log(pos_sim / (denominator ) ).mean()
    
    return loss
