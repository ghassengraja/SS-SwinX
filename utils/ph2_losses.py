import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1. - dice

class SupLoss(nn.Module):
    """
    Supervised Loss (SupLoss) using BCE and Dice Loss.
    """
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, pred, mask):
        """
        Args:
            pred: Decoder output logits (B, 1, H, W)
            mask: Ground truth mask (B, 1, H, W) or (B, H, W)
        """
        if pred.shape != mask.shape:
             if mask.dim() == 3:
                 mask = mask.unsqueeze(1)
        
        mask = mask.type_as(pred)
        
        return self.bce(pred, mask) + self.dice(pred, mask)

class ConsLoss(nn.Module):
    """
    Consistency Loss (ConsLoss) using MSE.
    """
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, ema_target):
        return self.mse(pred, ema_target)
