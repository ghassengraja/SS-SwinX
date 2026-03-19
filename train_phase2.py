import sys
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Dynamic root detection
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = None
possible_roots = [
    os.path.abspath(current_dir),
    os.path.abspath(os.path.join(current_dir, "..")),
    os.path.abspath(os.path.join(current_dir, "../.."))
]
for r in possible_roots:
    
    if os.path.isdir(os.path.join(r, "utils")) and os.path.isfile(os.path.join(r, "utils", "utils.py")):
        root_dir = r
        break

if root_dir is None:
    print("Error: Could not find utils folder")
    sys.exit(1)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from utils.utils import CombinedDataset, Config, get_region_split

if current_dir not in sys.path:
    sys.path.append(current_dir)

# Import SS-SwinX Config (for phase1 checkpoint path)
import importlib.util
_spec = importlib.util.spec_from_file_location("swin_utils", os.path.join(current_dir, "utils", "utils.py"))
_swin_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_swin_mod)
SwinConfig = _swin_mod.Config

_spec_loss = importlib.util.spec_from_file_location("ph2_losses", os.path.join(current_dir, "utils", "ph2_losses.py"))
_loss_mod = importlib.util.module_from_spec(_spec_loss)
_spec_loss.loader.exec_module(_loss_mod)
SupLoss = _loss_mod.SupLoss
ConsLoss = _loss_mod.ConsLoss

# Import Model
try:
    from network.SS_SwinX import SS_SwinX
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model_name = "SS_SwinX"
    log_dir = os.path.dirname(SwinConfig.p1_save_path) # the `checkpoints` folder
    os.makedirs(log_dir, exist_ok=True)
    
    # Dataset
    train_regions, val_regions = get_region_split(Config.sat_root, Config.uav_root)
    
    dataset = CombinedDataset(
        sat_root=Config.sat_root, 
        uav_root=Config.uav_root, 
        mode='segmentation', 
        regions=train_regions
    )
    
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    
    val_dataset = CombinedDataset(
        sat_root=Config.sat_root, 
        uav_root=Config.uav_root, 
        mode='segmentation', 
        regions=val_regions,
        is_train=False
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # EMA & Model Config
    ModelClass = SS_SwinX
    print(f"Initializing {ModelClass.__name__} with EMA...")
    model = SS_SwinX().to(device)
    ema_model = SS_SwinX().to(device)

    # Load Phase 1 pretrained encoder weights
    p1_ckpt = SwinConfig.p1_save_path
    loaded_pretrained = False
    if os.path.exists(p1_ckpt):
        state = torch.load(p1_ckpt, map_location=device)
        
        # Remap weights: add "Encoder." prefix
        new_state = {}
        for k, v in state.items():
            new_state[f"Encoder.{k}"] = v
            
        msg = model.load_state_dict(new_state, strict=False)
        
        # Filter expected missing keys (from the Decoder)
        real_missing = [k for k in msg.missing_keys if not k.startswith("Decoder.")]
        
        print(f"  Loaded Phase 1 encoder from {p1_ckpt}")
        if len(real_missing) > 0:
            print(f"    Missing encoder keys:  {len(real_missing)}")
        if len(msg.unexpected_keys) > 0:
            print(f"    Unexpected keys: {len(msg.unexpected_keys)}")
            
        # Also init EMA model with the same weights
        ema_model.load_state_dict(new_state, strict=False)
        loaded_pretrained = True
    else:
        print(f"  [WARN] Phase 1 checkpoint not found: {p1_ckpt} — training from scratch")
    for param in ema_model.parameters():
        param.detach_()
        
    criterion = SupLoss().to(device)
    consistency_criterion = ConsLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    def update_ema_variables(model, ema_model, alpha):
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)
            
    global_step = 0
    print("Starting Training ...")
    
    for epoch in range(args.epochs):
        model.train()
        ema_model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        train_loss = 0.0
        
        for batch in pbar:
            sat_img, uav_img, mask = batch
            sat_img = sat_img.to(device)
            uav_img = uav_img.to(device)
            mask = mask.float().to(device)

            optimizer.zero_grad()
            
            preds = model(sat_img, uav_img)
            
            pred_main = preds[-1]

            #Possiblity to add aux loss
            #pred_aux = preds[-2]

            #pred_aux_up = F.interpolate(pred_aux, size=mask.shape[2:], mode='bilinear', align_corners=False)
            loss_sup = criterion(pred_main, mask) #+ criterion(pred_aux_up, mask)
            
            with torch.no_grad():
                ema_preds = ema_model(sat_img, uav_img)
                ema_main = ema_preds[-1]
                
            loss_cons = consistency_criterion(pred_main, ema_main) 
            
            loss = loss_sup + 0.1 * loss_cons
            
            loss.backward()
            optimizer.step()
            
            update_ema_variables(model, ema_model, 0.96)
            global_step += 1
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': loss.item(), 'sup': loss_sup.item(), 'cons': loss_cons.item()})
            
        epoch_mean_loss = train_loss / len(dataloader)
        print(f"Epoch {epoch+1} Mean Loss: {epoch_mean_loss:.4f}")

    # --- Final Validation ---
    print("Running Final Validation...")
    model.eval()
    val_loss = 0.0
    val_pbar = tqdm(val_loader, desc="Validation")
    
    y_true_all = []
    y_prob_all = []
    
    with torch.no_grad():
        for batch in val_pbar:
            sat_img, uav_img, mask = batch
            sat_img = sat_img.to(device)
            uav_img = uav_img.to(device)
            mask = mask.float().to(device)

            preds = model(sat_img, uav_img)
            output = preds[-1]
            
            loss = criterion(output, mask)
            val_loss += loss.item()
            val_pbar.set_postfix({'loss': loss.item()})
            
            prob = torch.sigmoid(output).cpu().numpy().flatten()
            target = mask.long().cpu().numpy().flatten()
            target[target > 0] = 1  
            
            y_prob_all.extend(prob)
            y_true_all.extend(target)
            
    avg_val_loss = val_loss / len(val_loader)
    
    y_true_all = np.array(y_true_all, dtype=np.int32)
    y_pred_all = (np.array(y_prob_all, dtype=np.float32) > 0.5).astype(np.int32)
    
    tp = (y_pred_all & y_true_all).sum()
    fp = (y_pred_all & (1 - y_true_all)).sum()
    fn = ((1 - y_pred_all) & y_true_all).sum()
    
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    
    print(f"Final Validation Loss: {avg_val_loss:.4f}")
    print(f"Metrics: F1: {f1:.4f}, IoU: {iou:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}")
    
    torch.save(model.state_dict(), os.path.join(log_dir, "encoder_decoder.pth"))
    print(f"Saved Best Model to {log_dir}/encoder_decoder.pth")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    
    train(args)
