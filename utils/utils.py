import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from PIL import Image, ImageDraw
import numpy as np
from copy import deepcopy

# ---------------- CONFIGURATION ---------------- #
class Config:
    # --- Shared Paths ---
    sat_root = '../SUES-200/satellite-view'
    uav_root = '../SUES-200/drone-view'
    log_dir = "./utils"
    
    # --- Phase 1: Pretraining (Encoder) ---
    p1_epochs = 20
    p1_warmup = 5
    p1_lr = 1e-4 
    p1_wd = 5e-2
    p1_temp = 0.1
    p1_batch = 50 
    p1_save_path = "./checkpoints/encoder.pth"
    p1_pretrained = "./checkpoints/swinv2_tiny_patch4_window16_256.pth"
    
    num_workers = 32
    seed = 42
    
# ---------------- TRANSFORMS ---------------- #
# Result: resize -> augment (if train) -> final
resize_transform = transforms.Resize((256, 256), interpolation=InterpolationMode.BILINEAR)

# Augmentations
augment_transform = transforms.Compose([
    transforms.RandomApply([transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)], p=0.5),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=7)], p=0.5),
])

final_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# ---------------- DATASET ---------------- #
class CombinedDataset(Dataset):
    def __init__(self, sat_root, uav_root, regions=None, mode='pretrain', is_train=True):
        self.mode = mode
        self.is_train = is_train
        self.samples = [] 
        
        # 1. Get regions
        if regions is None:
            sat_regions = sorted([d for d in os.listdir(sat_root) if os.path.isdir(os.path.join(sat_root, d))])
            uav_regions = sorted([d for d in os.listdir(uav_root) if os.path.isdir(os.path.join(uav_root, d))])
            common_regions = sorted(list(set(sat_regions) & set(uav_regions)))
        else:
            common_regions = regions
        
        for region in common_regions:
            s_dir = os.path.join(sat_root, region)
            u_dir = os.path.join(uav_root, region)
            
            # Find Images
            s_imgs = [f for f in os.listdir(s_dir) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
            u_imgs = [f for f in os.listdir(u_dir) if f.lower().endswith(('png', 'jpg', 'jpeg'))]
            
            if not s_imgs or not u_imgs: continue
            
            s_path = os.path.join(s_dir, s_imgs[0])
            for u_img in u_imgs:
                u_path = os.path.join(u_dir, u_img)
                self.samples.append((s_path, u_path, common_regions.index(region)))
                
        print(f"[{mode.upper()} Dataset] Total Samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.mode == 'pretrain':
             sat_path, uav_path, label = self.samples[idx]
        else:
             sat_path, uav_path = self.samples[idx][:2]
        
        sat_img = Image.open(sat_path).convert("RGB")
        uav_img = Image.open(uav_path).convert("RGB")
        
        sat_img = resize_transform(sat_img)
        uav_img = resize_transform(uav_img)
        
        # MODE 1: Pretraining (Return Pairs)
        if self.mode == 'pretrain':
            # Apply Augmentations independently
            if self.is_train:
                # 1. Geometric Augments 
                if np.random.random() < 0.5: sat_img = sat_img.transpose(Image.FLIP_LEFT_RIGHT)
                if np.random.random() < 0.5: uav_img = uav_img.transpose(Image.FLIP_LEFT_RIGHT)
                
                if np.random.random() < 0.5: sat_img = sat_img.transpose(Image.FLIP_TOP_BOTTOM)
                if np.random.random() < 0.5: uav_img = uav_img.transpose(Image.FLIP_TOP_BOTTOM)
                
                # 2. Color Augments
                sat_img = augment_transform(sat_img)
                uav_img = augment_transform(uav_img)
                
            sat_img = final_transform(sat_img)
            uav_img = final_transform(uav_img)

            return sat_img, uav_img, torch.tensor(label, dtype=torch.long)
            
        # MODE 2: Segmentation (Return CutMix Triplet)
        elif self.mode == 'segmentation':
            W, H = uav_img.size
            mix_img = uav_img.copy()
            mask_img = torch.zeros((1, H, W), dtype=torch.float32)

            # 85% CutMix probability
            if np.random.rand() < 0.85:
                # Random Intruder (for CutMix)
                rand_idx = np.random.randint(0, len(self.samples))
                intruder_path = self.samples[rand_idx][1]
                intruder_img = Image.open(intruder_path).convert('RGB')
                intruder_img = resize_transform(intruder_img)
                
                # Color matching: normalize intruder to match UAV image statistics
                uav_np = np.array(uav_img, dtype=np.float32)
                intruder_np = np.array(intruder_img, dtype=np.float32)
                
                for c in range(3):
                    uav_mean, uav_std = uav_np[:,:,c].mean(), uav_np[:,:,c].std() + 1e-6
                    int_mean, int_std = intruder_np[:,:,c].mean(), intruder_np[:,:,c].std() + 1e-6
                    intruder_np[:,:,c] = (intruder_np[:,:,c] - int_mean) / int_std * uav_std + uav_mean
                
                intruder_np = np.clip(intruder_np, 0, 255).astype(np.uint8)
                intruder_img = Image.fromarray(intruder_np)
                
                # Multiple patches (1-3 patches per image)
                num_patches = np.random.randint(1, 4)
                
                for _ in range(num_patches):
                    #  patches: 8 to 32 px
                    w_box = np.random.randint(H // 32, H // 8)
                    h_box = np.random.randint(W // 32, W // 8)
                    
                    # Ensure box fits in image
                    w_box = min(w_box, W - 1)
                    h_box = min(h_box, H - 1)
                    
                    x1 = np.random.randint(0, max(1, W - w_box))
                    y1 = np.random.randint(0, max(1, H - h_box))
                    
                    # Random source position in intruder
                    src_x = np.random.randint(0, max(1, W - w_box))
                    src_y = np.random.randint(0, max(1, H - h_box))
                    
                    patch = intruder_img.crop((src_x, src_y, src_x+w_box, src_y+h_box))
                    
                    shape_type = np.random.choice(['rect','ellipse','triangle','polygon'])
                    
                    shape_mask = Image.new('L', (w_box, h_box), 0)
                    draw = ImageDraw.Draw(shape_mask)
                    
                    if shape_type == 'rect':
                        draw.rectangle((0, 0, w_box, h_box), fill=255)
                    elif shape_type == 'ellipse':
                        draw.ellipse((0, 0, w_box, h_box), fill=255)
                    elif shape_type == 'triangle':
                        pt1 = (np.random.randint(0, w_box), np.random.randint(0, h_box))
                        pt2 = (np.random.randint(0, w_box), np.random.randint(0, h_box))
                        pt3 = (np.random.randint(0, w_box), np.random.randint(0, h_box))
                        draw.polygon([pt1, pt2, pt3], fill=255)
                    elif shape_type == 'polygon':
                        n_verts = np.random.randint(5, 7)
                        vertices = [(np.random.randint(0, w_box), np.random.randint(0, h_box)) 
                                    for _ in range(n_verts)]
                        draw.polygon(vertices, fill=255)
                    
                    
                    from PIL import ImageFilter
                    blur_radius = max(1, min(w_box, h_box) // 8)
                    shape_mask_blurred = shape_mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                    
                    mix_img.paste(patch, (x1, y1), mask=shape_mask_blurred)
                    
                    mask_np = np.array(shape_mask_blurred, dtype=np.float32) / 255.0
                    mask_tensor = torch.from_numpy(mask_np)
                    mask_tensor = (mask_tensor > 0.5).float()
                    
                    mask_img[0, y1:y1+h_box, x1:x1+w_box] = torch.maximum(
                        mask_img[0, y1:y1+h_box, x1:x1+w_box], mask_tensor
                    )
            
            if self.is_train:
                sat_img = augment_transform(sat_img)
                mix_img = augment_transform(mix_img)
                
            sat_img = final_transform(sat_img)
            mix_img = final_transform(mix_img)
            
            return sat_img, mix_img, mask_img

# ---------------- EMA CLASS ---------------- #
class ModelEMA:
    def __init__(self, model, decay=0.996, device=None):
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay
        self.device = device
        if self.device is not None:
            self.module.to(device=device)

    def update(self, model):
        with torch.no_grad():
            for ema_v, model_v in zip(self.module.state_dict().values(), model.state_dict().values()):
                if self.device is not None:
                    model_v = model_v.to(device=self.device)
                ema_v.copy_(self.decay * ema_v + (1. - self.decay) * model_v)

# ---------------- PROJECTION HEAD ---------------- #
class ProjectionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)



# ---------------- HELPER FUNCTIONS ---------------- #
import json

def get_region_split(sat_root, uav_root, seed=42, split_ratio=0.8, split_file='./utils/split.json'):
    """
    Finds common regions, matches satellite and UAV data, 
    and returns deterministic train/val split of region NAMES.
    Persists split to split.json to ensure consistency across models.
    """
    split_path = split_file
    
    split_dir = os.path.dirname(split_path)
    if not os.path.exists(split_dir) and not os.path.exists(split_path):
         pass

    if os.path.exists(split_path):
        print(f"[get_region_split] Loading split from {split_path}")
        with open(split_path, 'r') as f:
            data = json.load(f)
            return data['train'], data['val']
            
    sat_regions = sorted([d for d in os.listdir(sat_root) if os.path.isdir(os.path.join(sat_root, d))])
    uav_regions = sorted([d for d in os.listdir(uav_root) if os.path.isdir(os.path.join(uav_root, d))])
    common_regions = sorted(list(set(sat_regions) & set(uav_regions)))
    
    print(f"[get_region_split] Found {len(common_regions)} Common Regions.")
    
    np.random.seed(seed)
    np.random.shuffle(common_regions)
    
    split_idx = int(split_ratio * len(common_regions))
    train_regions = common_regions[:split_idx]
    val_regions = common_regions[split_idx:]
    
    print(f"[get_region_split] Train Regions: {len(train_regions)} | Val Regions: {len(val_regions)}")
    
    with open(split_path, 'w') as f:
        json.dump({'train': train_regions, 'val': val_regions}, f, indent=4)
    print(f"[get_region_split] Saved split to {split_path}")
    
    return train_regions, val_regions

