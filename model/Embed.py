import torch.nn as nn
import torch
from basicsr.archs.arch_util import to_2tuple

class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: b, h*w, c
        """
        h, w = self.input_resolution
        b, seq_len, c = x.shape
        assert seq_len == h * w, 'input feature has wrong size'
        assert h % 2 == 0 and w % 2 == 0, f'x size ({h}*{w}) are not even.'

        x = x.view(b, h, w, c)

        x0 = x[:, 0::2, 0::2, :]  # b h/2 w/2 c
        x1 = x[:, 1::2, 0::2, :]  # b h/2 w/2 c
        x2 = x[:, 0::2, 1::2, :]  # b h/2 w/2 c
        x3 = x[:, 1::2, 1::2, :]  # b h/2 w/2 c
        x = torch.cat([x0, x1, x2, x3], -1)  # b h/2 w/2 4*c
        x = x.view(b, -1, 4 * c)  # b h/2*w/2 4*c

        x = self.norm(x)
        x = self.reduction(x)

        return x

class PatchEmbed(nn.Module):
    """
    图像到补丁嵌入的模块。

    Args:
        img_size (int): 图像大小。默认值为224。
        patch_size (int): 补丁大小。默认值为4。
        in_chans (int): 输入图像的通道数。默认值为3。
        embed_dim (int): 线性投影输出的通道数。默认值为96。
        norm_layer (nn.Module, optional): 归一化层。默认值为None。
    """
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)  # 确保图像大小为元组形式
        patch_size = to_2tuple(patch_size)  # 确保补丁大小为元组形式
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        # 如果指定了归一化层，则添加
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """
        前向传播过程。

        Args:
            x (torch.Tensor): 输入特征，形状为 [B, C, H, W]

        Returns:
            torch.Tensor: 嵌入后的补丁，形状为 [B, N, C]
        """
        x = x.flatten(2).transpose(1, 2)  # [B, C, H, W] -> [B, C, H*W] -> [B, H*W, C]
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    """
    补丁嵌入到图像的还原模块。

    Args:
        img_size (int): 图像大小。默认值为224。
        patch_size (int): 补丁大小。默认值为4。
        in_chans (int): 输入图像的通道数。默认值为3。
        embed_dim (int): 线性投影输出的通道数。默认值为96。
        norm_layer (nn.Module, optional): 归一化层。默认值为None。
    """
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)  # 确保图像大小为元组形式
        patch_size = to_2tuple(patch_size)  # 确保补丁大小为元组形式
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        """
        前向传播过程。

        Args:
            x (torch.Tensor): 输入特征，形状为 [B, N, C]
            x_size (tuple[int]): 输入特征的高度和宽度。

        Returns:
            torch.Tensor: 还原后的特征图，形状为 [B, C, H, W]
        """
        x = x.transpose(1, 2).contiguous().view(x.shape[0], self.embed_dim, x_size[0], x_size[1])  # [B, N, C] -> [B, C, H, W]
        return x