import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List
from torch.utils.checkpoint import checkpoint
from timm.layers import trunc_normal_

def to_2tuple(x):
    """Convert input to a 2-tuple."""
    if isinstance(x, (list, tuple)):
        return x
    return (x, x)

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in residual blocks)."""
    def __init__(self, drop_prob: float = 0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)

def drop_path(x: torch.Tensor, drop_prob: float = 0., training: bool = False) -> torch.Tensor:
    """Drop paths (stochastic depth) per sample. Adapted from timm."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Partition input tensor into non-overlapping windows.
    Args:
        x (torch.Tensor): Input tensor of shape (B, H, W, C).
        window_size (int): Window size.
    Returns:
        torch.Tensor: Tensor of shape (num_windows * B, window_size, window_size, C).
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Reverse window partitioning.
    Args:
        windows (torch.Tensor): Tensor of shape (num_windows * B, window_size, window_size, C).
        window_size (int): Window size.
        H (int): Height of the original feature map.
        W (int): Width of the original feature map.
    Returns:
        torch.Tensor: Reconstructed tensor of shape (B, H, W, C).
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

def compute_attention_mask(input_resolution: Tuple[int, int], window_size: int, shift_size: int, device: torch.device) -> torch.Tensor:
    """
    Compute attention mask for shifted windows.
    Args:
        input_resolution (Tuple[int, int]): Resolution (H, W).
        window_size (int): Window size.
        shift_size (int): Shift size.
        device (torch.device): Device on which to create the mask.
    Returns:
        torch.Tensor: Attention mask tensor.
    """
    H, W = input_resolution
    img_mask = torch.zeros((1, H, W, 1), device=device)
    h_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    w_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_windows = window_partition(img_mask, window_size)
    mask_windows = mask_windows.view(-1, window_size * window_size)
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
    return attn_mask

class Mlp(nn.Module):
    """
    Multilayer perceptron.
    """
    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None,
                 act_layer=nn.GELU, drop: float = 0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class PatchEmbed(nn.Module):
    """
    Image-to-Patch Embedding.
    """
    def __init__(self, img_size: int = 224, patch_size: int = 4, in_chans: int = 3,
                 embed_dim: int = 96, norm_layer: Optional[nn.Module] = None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        if H != self.img_size[0] or W != self.img_size[1]:
            raise ValueError(f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]}).")
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        if self.norm is not None:
            x = self.norm(x)
        return x

class ChannelAttention(nn.Module):
    """
    Channel self-attention (CA) + DWC, for Swin-style blocks.
    Input:  x of shape (B, N, C) where N = H*W
    Output: same shape (B, N, C)
    """
    def __init__(self, dim: int, num_heads: int,
                 qkv_bias: bool = True,
                 attn_drop: float = 0.,
                 proj_drop: float = 0.) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Q,K,V projections over channels
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None

        # Depthwise conv for "rank restoration" (3x3 DWC over spatial)
        self.dwc = nn.Conv2d(dim, dim, kernel_size=3, padding=1,
                             groups=dim, bias=True)

        # Learnable scale for attention logits
        self.scale = nn.Parameter(torch.ones(1))
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor,
                hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """
        x:  (B, N, C)
        hw: (H, W) so that N = H*W (needed for DWC)
        """
        B, N, C = x.shape
        assert C == self.dim

        # Q,K,V along channels
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat(
                (
                    self.q_bias,
                    torch.zeros_like(self.v_bias, requires_grad=False),
                    self.v_bias
                ),
                dim=0
            )  # (3C,)

        qkv = F.linear(x, self.qkv.weight, bias=qkv_bias)  # (B, N, 3C)
        qkv = qkv.view(B, N, 3, self.num_heads, self.head_dim)  # (B, N, 3, h, d)
        qkv = qkv.permute(2, 0, 1, 3, 4)  # (3, B, N, h, d)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (B, N, h, d)

        # Merge heads into channel axis: (B, N, C)
        q = q.reshape(B, N, C)
        k = k.reshape(B, N, C)
        v = v.reshape(B, N, C)

        # Channel-domain tensors: (B, C, N)
        q_c = q.transpose(1, 2)
        k_c = k.transpose(1, 2)
        v_c = v.transpose(1, 2)

        # Channel self-attention: (B, C, C)
        attn = torch.bmm(k_c, q_c.transpose(1, 2))  # K * Q^T
        attn = attn * self.scale
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        # Apply attention over channels
        z_c = torch.bmm(attn, v_c)  # (B, C, N)

        # DWC over spatial dimension (rank restoration)
        if hw is not None:
            H, W = hw
            assert H * W == N
            z_spatial = z_c.view(B, C, H, W)
            z_spatial = self.dwc(z_spatial)
            z_c = z_spatial.view(B, C, N)

        # Back to (B, N, C)
        z = z_c.transpose(1, 2)
        z = self.proj(z)
        z = self.proj_drop(z)
        return z

class CrossChannelAttention(nn.Module):
    """
    Channel cross-attention (CA) + DWC.
    x: query (B, N, C)
    y: key/value (B, N, C)
    """
    def __init__(self, dim: int, num_heads: int,
                 qkv_bias: bool = True,
                 attn_drop: float = 0.,
                 proj_drop: float = 0.) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # Separate projections for Q (from x) and K,V (from y)
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv_proj = nn.Linear(dim, dim * 2, bias=qkv_bias)

        # Depthwise conv for rank restoration
        self.dwc = nn.Conv2d(dim, dim, kernel_size=3, padding=1,
                             groups=dim, bias=True)

        self.scale = nn.Parameter(torch.ones(1))
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, y: torch.Tensor,
                hw: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        """
        x:  (B, N, C)  - query
        y:  (B, N, C)  - key/value
        hw: (H, W) so that N = H*W (needed for DWC)
        """
        B_q, N, C = x.shape
        B_k, N_y, C_y = y.shape
        assert C == self.dim and C_y == C and N_y == N

        # Match batch sizes
        if B_q > B_k:
            if B_k == 1:
                y = y.expand_as(x)
            else:
                y = y.repeat(B_q // B_k, 1, 1)
            B = B_q
        elif B_q < B_k:
            if B_q == 1:
                x = x.expand_as(y)
            else:
                x = x.repeat(B_k // B_q, 1, 1)
            B = B_k
        else:
            B = B_q

        # Q from x, K,V from y
        q = self.q_proj(x)              # (B, N, C)
        kv = self.kv_proj(y)            # (B, N, 2C)
        kv = kv.view(B, N, 2, C)
        k, v = kv[:, :, 0, :], kv[:, :, 1, :]   # each (B, N, C)

        # Channel-domain tensors
        q_c = q.transpose(1, 2)  # (B, C, N)
        k_c = k.transpose(1, 2)  # (B, C, N)
        v_c = v.transpose(1, 2)  # (B, C, N)

        # Channel cross-attention: (B, C, C)
        attn = torch.bmm(k_c, q_c.transpose(1, 2))  # K * Q^T
        attn = attn * self.scale
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        # Apply attention over channels
        z_c = torch.bmm(attn, v_c)  # (B, C, N)

        # DWC over spatial dimension
        if hw is not None:
            H, W = hw
            assert H * W == N
            z_spatial = z_c.view(B, C, H, W)
            z_spatial = self.dwc(z_spatial)
            z_c = z_spatial.view(B, C, N)

        # Back to (B, N, C)
        z = z_c.transpose(1, 2)
        z = self.proj(z)
        z = self.proj_drop(z)
        return z


class WindowSCHA(nn.Module):
    """
    Channel attention applied inside Swin windows,
    with optional cyclic shift for cross-window connectivity.
    Input:  x of shape (B, H*W, C)
    Output: same shape (B, H*W, C)
    """
    def __init__(self, dim: int, window_size: int, num_heads: int,
                 shift_size: int = 0,
                 qkv_bias: bool = True,
                 attn_drop: float = 0.,
                 proj_drop: float = 0.) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.ca = ChannelAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop
        )

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        x: (B, H*W, C)
        returns: (B, H*W, C)
        """
        B, L, C = x.shape
        assert L == H * W and C == self.dim
        Wh = Ww = self.window_size

        # (B, H, W, C)
        x = x.view(B, H, W, C)

        # cyclic shift (Swin SW-MSA style)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        # partition windows: (B*nW, Wh, Ww, C)
        x_windows = window_partition(x, Wh)
        x_windows = x_windows.view(-1, Wh * Ww, C)  # (B*nW, Nw, C)

        # channel attention inside each window
        x_windows = self.ca(x_windows, hw=(Wh, Ww))  # (B*nW, Nw, C)

        # merge windows back
        x_windows = x_windows.view(-1, Wh, Ww, C)
        x = window_reverse(x_windows, Wh, H, W)       # (B, H, W, C)

        # Reverse  cyclic shift
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = x.view(B, H * W, C)
        return x



class WindowCrossCHA(nn.Module):
    """
    Cross channel attention applied inside Swin windows,
    with optional cyclic shift for cross-window connectivity.
    x (query) and y (key/value) are windowed in sync.
    Input:  x, y of shape (B, H*W, C)
    Output: same shape (B, H*W, C)
    """
    def __init__(self, dim: int, window_size: int, num_heads: int,
                 shift_size: int = 0,
                 qkv_bias: bool = True,
                 attn_drop: float = 0.,
                 proj_drop: float = 0.) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        self.ca = CrossChannelAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=proj_drop
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        x: (B, H*W, C) - query
        y: (B, H*W, C) - key/value
        returns: (B, H*W, C)
        """
        B, L, C = x.shape
        assert L == H * W and C == self.dim
        Wh = Ww = self.window_size

        x = x.view(B, H, W, C)
        y = y.view(B, H, W, C)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            y = torch.roll(y, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        x_windows = window_partition(x, Wh).view(-1, Wh * Ww, C)
        y_windows = window_partition(y, Wh).view(-1, Wh * Ww, C)

        x_windows = self.ca(x_windows, y_windows, hw=(Wh, Ww))

        x_windows = x_windows.view(-1, Wh, Ww, C)
        x = window_reverse(x_windows, Wh, H, W)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = x.view(B, H * W, C)
        return x


class SwinTransformerBlock(nn.Module):
    """
    Swin-like block: window partition + channel attention per window,
    with alternating shifted windows for cross-window connectivity.
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int],
                 num_heads: int, window_size: int = 7,
                 shift_size: int = 0,
                 mlp_ratio: float = 4.,
                 qkv_bias: bool = True, drop: float = 0.,
                 attn_drop: float = 0., drop_path: float = 0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.norm1 = norm_layer(dim)
        self.attn = WindowSCHA(
            dim=dim,
            window_size=self.window_size,
            num_heads=num_heads,
            shift_size=self.shift_size,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim,
                       hidden_features=mlp_hidden_dim,
                       act_layer=act_layer,
                       drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W and C == self.dim

        shortcut = x
        x_norm = self.norm1(x)
        x = shortcut + self.drop_path(self.attn(x_norm, H, W))

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class CrossBlock(nn.Module):
    """
    Cross block using channel cross-attention,
    with optional cyclic shift for cross-window connectivity.
    x is updated using y (unidirectional).
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int],
                 num_heads: int, shift_size: int = 0,
                 window_size: int = 7,
                 mlp_ratio: float = 4.,
                 qkv_bias: bool = True, drop: float = 0.,
                 attn_drop: float = 0., drop_path: float = 0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.norm_q = norm_layer(dim)
        self.norm_kv = norm_layer(dim)

        self.attn = WindowCrossCHA(
            dim=dim,
            window_size=self.window_size,
            num_heads=num_heads,
            shift_size=self.shift_size,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm_mlp = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim,
                       hidden_features=mlp_hidden_dim,
                       act_layer=act_layer,
                       drop=drop)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, C)  - query sequence
        y: (B, N, C)  - key/value sequence
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W and C == self.dim

        shortcut = x
        x_q = self.norm_q(x)
        y_kv = self.norm_kv(y)
        x = shortcut + self.drop_path(self.attn(x_q, y_kv, H, W))

        x = x + self.drop_path(self.mlp(self.norm_mlp(x)))
        return x

class PatchMerging(nn.Module):
    """
    Patch merging layer for downsampling.
    """
    def __init__(self, input_resolution: Tuple[int, int], dim: int, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, H*W, C)
        Returns:
            Tensor of shape (B, (H/2)*(W/2), 2*C)
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        if L != H * W:
            raise ValueError("input feature has wrong size")
        if L != H * W:
            raise ValueError("input feature has wrong size")
        
        # Pad if H or W is odd
        if (H % 2 == 1) or (W % 2 == 1):
            x = x.view(B, H, W, C)
            x = x.permute(0, 3, 1, 2)
            padding = (0, W % 2, 0, H % 2)
            x = F.pad(x, padding, "constant", 0)
            x = x.permute(0, 2, 3, 1)
            H, W = x.shape[1], x.shape[2] # Update dimensions
            L = H * W
            x = x.view(B, L, C)

        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = x.view(B, -1, 4 * C)
        x = self.reduction(x)
        x = self.norm(x)
        return x

class BasicLayer(nn.Module):
    """
    A basic layer (one stage), using Swin-like staging but channel attention.
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int],
                 depth: int, num_heads: int, window_size: int,
                 mlp_ratio: float = 4., qkv_bias: bool = True,
                 drop: float = 0., attn_drop: float = 0.,
                 drop_path: List[float] = 0.,
                 norm_layer=nn.LayerNorm,
                 downsample: Optional[nn.Module] = None,
                 use_checkpoint: bool = False,
                 pretrained_window_size: int = 0) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer
            )
            for i in range(depth)
        ])

        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) \
            if downsample is not None else None

    def forward(self, x: torch.Tensor):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint(blk, x)
            else:
                x = blk(x)

        if self.downsample is not None:
            y = self.downsample(x)
        else:
            y = x

        return x, y


class CrossLayer(nn.Module):
    """
    Cross layer using channel cross-attention.
    x and y are updated mutually by stacked CrossBlock blocks.
    """
    def __init__(self, dim: int, input_resolution: Tuple[int, int],
                 depth: int, num_heads: int, window_size: int,
                 mlp_ratio: float = 4., qkv_bias: bool = True,
                 drop: float = 0., attn_drop: float = 0.,
                 drop_path: List[float] = 0.,
                 norm_layer=nn.LayerNorm,
                 downsample: Optional[nn.Module] = None,
                 use_checkpoint: bool = False,
                 pretrained_window_size: int = 0) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            CrossBlock(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer
            )
            for i in range(depth)
        ])

        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) \
            if downsample is not None else None

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x, y: (B, N, C), N = H*W
        Mutual update: x attends to y, y attends to x in each block.
        """
        for blk in self.blocks:
            if self.use_checkpoint:
                # needs a wrapper for checkpoint; keeping simple path
                x_new = blk(x, y)
                y_new = blk(y, x)
            else:
                x_new = blk(x, y)
                y_new = blk(y, x)
            x, y = x_new, y_new

        if self.downsample is not None:
            x = self.downsample(x)
            y = self.downsample(y)

        return x, y


class SwinTransformerV2Cross(nn.Module):
    """
    Swin-like backbone with channel attention instead of spatial attention,
    and a final cross-attention stage between two image inputs.
    """
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, pretrained_window_sizes=[0, 0, 0, 0], **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.norm_res = nn.ModuleList()

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None
        )
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        if self.ape:
            self.absolute_pos_embed1 = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed1, std=.02)
            self.absolute_pos_embed2 = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed2, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        total_depth = 2 * sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            is_cross_layer = (i_layer == self.num_layers - 1)
            LayerType = CrossLayer if is_cross_layer else BasicLayer

            layer_args = dict(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                  patches_resolution[1] // (2 ** i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
                pretrained_window_size=pretrained_window_sizes[i_layer]
            )
            self.layers.append(LayerType(**layer_args))
            self.norm_res.append(norm_layer(int(embed_dim * 2 ** i_layer)))

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveMaxPool1d(1)

        self.apply(self._init_weights)
        for layer in self.layers:
            if hasattr(layer, "_init_respostnorm"):
                layer._init_respostnorm()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {"cpb_mlp", "logit_scale", "relative_position_bias_table"}

    def forward(self, x, y):
        x, y = self.patch_embed(x), self.patch_embed(y)

        if self.ape:
            x = x + self.absolute_pos_embed1
            y = y + self.absolute_pos_embed2

        x, y = self.pos_drop(x), self.pos_drop(y)

        residuals_x, residuals_y = [], []

        # stages 0..N-1: BasicLayer
        for i, layer in enumerate(self.layers[:-1]):
            x_feat, x = layer(x)
            y_feat, y = layer(y)
            residuals_x.append(self.norm_res[i](x_feat))
            residuals_y.append(self.norm_res[i](y_feat))

        # final stage: CrossLayer
        x, y = self.layers[-1](x, y)

        x, y = self.norm(x), self.norm(y)
        return x, y, residuals_x, residuals_y
    
   
        