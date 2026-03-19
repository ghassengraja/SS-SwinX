import torch
import torchvision
import numpy as np
import math
import os
import argparse
import numpy as np
import math
import os

from network.SwinV2CrossChannel import SwinTransformerV2Cross

# Using local utils package
from utils.InfonCELoss import InfonceLoss
from utils.LAMB import LAMB
from utils.utils import CombinedDataset, ProjectionHead, Config, get_region_split

from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------- PHASE 1: PRETRAINING ---------------- #
def run_pretraining(train_regions, val_regions, device, args):
    print("\n" + "="*40)
    print("PHASE 1: ENCODER PRETRAINING")
    print("="*40 + "\n")
    
    # Overwrite Config Defaults with Args
    Config.p1_epochs = args.epochs
    Config.p1_batch = args.batch_size
    Config.p1_lr = args.lr
    
    # ---  RESUME CHECK ---
    if os.path.exists(Config.p1_save_path):
        print(f"Phase 1 Checkpoint found at {Config.p1_save_path}")
        print("Skipping Phase 1 Training and Loading Pretrained Model...")
        
        # Model load weights
        model = SwinTransformerV2Cross(
            img_size=256, patch_size=4, embed_dim=96,
            depths=[2,2,6,2], num_heads=[3,6,12,24],
            window_size=16
        ).to(device)
        
        state_dict = torch.load(Config.p1_save_path)
        model.load_state_dict(state_dict)
        return model

    # Datasets with MODE='pretrain'
    train_ds = CombinedDataset(Config.sat_root, Config.uav_root, regions=train_regions, mode='pretrain', is_train=True)
    val_ds = CombinedDataset(Config.sat_root, Config.uav_root, regions=val_regions, mode='pretrain', is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=Config.p1_batch, shuffle=True, 
                              num_workers=Config.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=Config.p1_batch, shuffle=False, 
                            num_workers=Config.num_workers, drop_last=True)
    
    # Model (Encoder)
    model = SwinTransformerV2Cross(
        img_size=256, patch_size=4, embed_dim=96,
        depths=[2,2,6,2], num_heads=[3,6,12,24],
        window_size=16
    ).to(device)
    
    # Projection Head
    proj_head = ProjectionHead(in_dim=768, hidden_dim=512, out_dim=128).to(device)
    
    # Load ImageNet Weights
    if os.path.exists(Config.p1_pretrained):
        try:
            checkpoint = torch.load(Config.p1_pretrained, map_location=device)
            state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
            
            msg = model.load_state_dict(state_dict, strict=False)
            print(f"Loaded ImageNet Pretrained Weights. Msg: {msg}")
        except Exception as e:
            print(f"Failed to load ImageNet weights: {e}")
    
    # Optimization (Encoder + Projection Head) - LAMB Optimizer
    named_params = list(model.named_parameters()) + list(proj_head.named_parameters())
    param_list = [p for _, p in named_params]
    param_names = [n for n, _ in named_params]
    opt = LAMB(
        [{'params': param_list, 'names': param_names}],
        lr=Config.p1_lr,
        betas=(0.9, 0.999),
        eps=1e-6,
        weight_decay=Config.p1_wd,
        exclude_from_weight_decay=['bias', 'norm'],
        exclude_from_layer_adaptation=['bias', 'norm']
    )
    
    sch = SequentialLR(
        opt,
        [LinearLR(opt, 0.1, 1.0, Config.p1_warmup),
         CosineAnnealingLR(opt, Config.p1_epochs - Config.p1_warmup)],
        milestones=[Config.p1_warmup]
    )
    
    scaler = torch.cuda.amp.GradScaler()
    best_loss = 1e9
    
    # Ensure checkpoint directory exists
    os.makedirs(os.path.dirname(Config.p1_save_path), exist_ok=True)
    
    for epoch in range(Config.p1_epochs):
        model.train()
        proj_head.train()
        tot, pos, neg, acc = 0, 0, 0, 0
        
        pbar = tqdm(train_loader, desc=f"[P1] Ep {epoch+1}/{Config.p1_epochs}")
        
        for batch_idx, (sat, uav, region_index) in enumerate(pbar):
            sat, uav, region_index = sat.to(device), uav.to(device), region_index.to(device)
            
            with torch.cuda.amp.autocast():
                fu, fs, _, _ = model(uav, sat)
                
                # Project features
                zu = proj_head(fu.mean(dim=1))
                zs = proj_head(fs.mean(dim=1))
                
                # Pass region_index to mask false negatives
                loss = InfonceLoss(zu, zs, Config.p1_temp, region_index=region_index)
                
                pu = F.normalize(zu, dim=-1)
                ps = F.normalize(zs, dim=-1)
                pos_sim = (pu*ps).sum(1).mean()
                neg_sim = (pu*ps.roll(1,0)).sum(1).mean()
                
                logits = torch.matmul(pu, ps.T)
                
                # --- Strict Instance-Level Top-1 Accuracy ---
                targets = torch.arange(pu.size(0), device=pu.device)
                acc1 = (logits.argmax(dim=1) == targets).float().mean()
            
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            
            tot += loss.item()
            pos += pos_sim.item()
            neg += neg_sim.item()
            acc += acc1.item()
            
            pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'Acc': f"{acc1.item()*100:.1f}%"})
        
        # --- VALIDATION ---
        model.eval()
        proj_head.eval()
        val_acc = 0.0
        all_v_zu, all_v_zs, all_v_region_index = [], [], []
        
        with torch.no_grad():
            for val_batch in val_loader:
                v_sat, v_uav, v_region_index = val_batch
                v_sat, v_uav, v_region_index = v_sat.to(device), v_uav.to(device), v_region_index.to(device)
                
                v_fu, v_fs, _, _ = model(v_uav, v_sat)
                v_zu = proj_head(v_fu.mean(dim=1))
                v_zs = proj_head(v_fs.mean(dim=1))
                
                v_pu = F.normalize(v_zu, dim=-1)
                v_ps = F.normalize(v_zs, dim=-1)
                v_logits = torch.matmul(v_pu, v_ps.T)
                v_targets = torch.arange(v_pu.size(0), device=v_pu.device)
                val_acc += (v_logits.argmax(dim=1) == v_targets).float().mean().item()
                
                all_v_zu.append(v_zu.cpu())
                all_v_zs.append(v_zs.cpu())
                all_v_region_index.append(v_region_index.cpu())
                
        all_v_zu = torch.cat(all_v_zu, dim=0).to(device)
        all_v_zs = torch.cat(all_v_zs, dim=0).to(device)
        all_v_region_index = torch.cat(all_v_region_index, dim=0).to(device)
        
        num_val = all_v_zu.size(0)
        indices = torch.randperm(num_val, device=device)
        all_v_zu = all_v_zu[indices]
        all_v_zs = all_v_zs[indices]
        all_v_region_index = all_v_region_index[indices]
        
        val_loss = 0.0
        num_batches = num_val // Config.p1_batch
        
        for i in range(num_batches):
            b_zu = all_v_zu[i*Config.p1_batch : (i+1)*Config.p1_batch]
            b_zs = all_v_zs[i*Config.p1_batch : (i+1)*Config.p1_batch]
            b_region_index = all_v_region_index[i*Config.p1_batch : (i+1)*Config.p1_batch]
            
            v_l = InfonceLoss(b_zu, b_zs, Config.p1_temp, region_index=b_region_index)
            val_loss += v_l.item()
                
        avg_val_loss = val_loss / num_batches
        avg_val_acc = val_acc / len(val_loader)
        print(f"Validation Loss: {avg_val_loss:.4f} | Acc: {avg_val_acc*100:.2f}%")
        
        sch.step()
        
        avg_loss = tot / len(train_loader)
        avg_acc = acc / len(train_loader)
        avg_pos = pos / len(train_loader)
        avg_neg = neg / len(train_loader)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            print(f"New Best Phase 1 Loss: {best_loss:.4f}. Saving...")
            torch.save(model.state_dict(), Config.p1_save_path)
    
    # Reload best model weights for Phase 2
    model.load_state_dict(torch.load(Config.p1_save_path))
    print("Phase 1 Complete. Best Model Loaded.")
    return model

# ---------------- MAIN ORCHESTRATION ---------------- #
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. GLOBAL DATA SPLIT
    print("\n[Global Data Split]")
    import json
    split_path = os.path.join(Config.log_dir, "split.json")
    
    if os.path.exists(split_path):
        print(f"Loading existing data split from {split_path}")
        with open(split_path, "r") as f:
            data = json.load(f)
            train_regions = data["train"]
            val_regions = data["val"]
        print(f"Loaded {len(train_regions)} Train and {len(val_regions)} Val regions.")
    else:
        print("Creating new split...")
        train_regions, val_regions = get_region_split(Config.sat_root, Config.uav_root, seed=Config.seed)
        
        with open(split_path, "w") as f:
            json.dump({"train": train_regions, "val": val_regions}, f)
        print(f"Saved data split to {split_path}")

    # 2. RUN PHASE 1
    encoder_model = run_pretraining(train_regions, val_regions, device, args)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=Config.p1_epochs)
    parser.add_argument('--batch_size', type=int, default=Config.p1_batch)
    parser.add_argument('--lr', type=float, default=Config.p1_lr)
    args = parser.parse_args()
    
    main(args)
