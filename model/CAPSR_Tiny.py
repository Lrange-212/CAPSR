import math
import torch
import torch.nn as nn
from thop import profile
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY
from basicsr.archs.arch_util import to_2tuple, trunc_normal_
from timm.models.layers import DropPath
from einops import rearrange
from model.Embed import PatchEmbed, PatchUnEmbed
from model.Windowprocess import window_partition, window_reverse

# ---------------------------------------------
#       1. Dynamic Sparse Self-Attention
# ---------------------------------------------
class DSA(nn.Module):
    """Dynamic Sparse Self-Attention，用于替换原先的 CAB。
    """
    def __init__(self, dim, num_heads, bias):
        super(DSA, self).__init__()
        self.num_heads = num_heads

        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.attn_drop = nn.Dropout(0.)

        # K 值分割比例
        self.alpha_1 = nn.Parameter(torch.tensor([0.15]), requires_grad=True)  # 范围[0,0.3]
        self.alpha_2 = nn.Parameter(torch.tensor([0.45]), requires_grad=True)  # 范围[0.3,0.6]
        self.alpha_3 = nn.Parameter(torch.tensor([0.75]), requires_grad=True)  # 范围[0.6,0.9]

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        _, _, C, _ = q.shape  # C=30

        # 动态调整K值
        k1 = int(torch.clamp(self.alpha_1, 0, 0.3) * C)
        k2 = int(torch.clamp(self.alpha_2, 0.3, 0.6) * C)
        k3 = int(torch.clamp(self.alpha_3, 0.6, 0.9) * C)

        # 三个掩码，分别对应不同的top-k
        mask1 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask2 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)
        mask3 = torch.zeros(b, self.num_heads, C, C, device=x.device, requires_grad=False)

        # Q K 相似度
        attn = (q @ k.transpose(-2, -1)) * self.temperature  # b, 1, C, C

        # 分别取 top-k 并 softmax
        index1 = torch.topk(attn, k=k1, dim=-1, largest=True)[1]
        mask1.scatter_(-1, index1, 1.0)
        attn1 = torch.where(mask1 > 0, attn, torch.full_like(attn, float('-inf')))
        attn1 = attn1.softmax(dim=-1)

        index2 = torch.topk(attn, k=k2, dim=-1, largest=True)[1]
        mask2.scatter_(-1, index2, 1.0)
        attn2 = torch.where(mask2 > 0, attn, torch.full_like(attn, float('-inf')))
        attn2 = attn2.softmax(dim=-1)

        index3 = torch.topk(attn, k=k3, dim=-1, largest=True)[1]
        mask3.scatter_(-1, index3, 1.0)
        attn3 = torch.where(mask3 > 0, attn, torch.full_like(attn, float('-inf')))
        attn3 = attn3.softmax(dim=-1)

        self.attn1_matrix = attn3.detach()  # 将结果保存到模块属性中，以便之后在外部读取

        out = (attn1 @ v) + (attn2 @ v) + (attn3 @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out


# ---------------------------------------------
#       2. MLP
# ---------------------------------------------
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class SAIM(nn.Module):
    """Scale Aware Interaction Module"""

    def __init__(self, dim, bias, dropout_rate=0.1, layer_scale_init_value=1e-6):
        super(SAIM, self).__init__()
        self.hidden_features = dim

        # 定义多尺度分支：3×3, 5×5, 7×7 深度可分离卷积
        self.dwconv3 = nn.Conv2d(
            self.hidden_features, self.hidden_features,
            kernel_size=3, stride=1, padding=1,
            groups=self.hidden_features, bias=bias
        )
        self.dwconv5 = nn.Conv2d(
            self.hidden_features, self.hidden_features,
            kernel_size=5, stride=1, padding=2,
            groups=self.hidden_features, bias=bias
        )
        self.dwconv7 = nn.Conv2d(
            self.hidden_features, self.hidden_features,
            kernel_size=7, stride=1, padding=3,
            groups=self.hidden_features, bias=bias
        )
        self.act = nn.GELU()

        # Dropout layer after activation to introduce regularization
        self.dropout = nn.Dropout2d(p=dropout_rate)

        # 用于生成每个尺度分支的权重，保留了 H×W 的空间信息
        self.fc_local = nn.Sequential(
            nn.Conv2d(self.hidden_features, self.hidden_features // 6, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(self.hidden_features // 6, 3, kernel_size=3, padding=1, bias=True)
        )

        # 融合三个分支后，使用 1×1 卷积将通道数恢复到原始维度
        self.project_out = nn.Conv2d(self.hidden_features * 3, dim, kernel_size=1, bias=bias)

        # Gamma for residual scaling (layer scale)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim, 1, 1)),
                                  requires_grad=True) if layer_scale_init_value > 0 else None

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): 输入特征，形状为 (B, dim, H, W)
        Returns:
            torch.Tensor: 输出特征，形状为 (B, dim, H, W)
        """
        # 计算三个不同尺度的分支
        x3 = self.act(self.dwconv3(x))  # 3×3 分支
        x5 = self.act(self.dwconv5(x))  # 5×5 分支
        x7 = self.act(self.dwconv7(x))  # 7×7 分支

        # 在特征图后面加入Dropout来做正则化
        x3 = self.dropout(x3)
        x5 = self.dropout(x5)
        x7 = self.dropout(x7)

        # 融合分支信息
        U = x3 + x5 + x7

        # 利用局部卷积（保留 H×W 尺寸）预测三个分支的注意力权重
        scale_attn = self.fc_local(U)  # 输出形状: (B, 3, H, W)
        scale_attn = torch.softmax(scale_attn, dim=1)  # 在分支维度上做 softmax

        # 对每个分支分别加权
        X3 = x3 * scale_attn[:, 0:1, :, :]
        X5 = x5 * scale_attn[:, 1:2, :, :]
        X7 = x7 * scale_attn[:, 2:3, :, :]

        # 拼接并投影到原始维度
        out = torch.cat([X3, X5, X7], dim=1)
        out = self.project_out(out)

        # Apply residual scaling if gamma is not None
        if self.gamma is not None:
            # Expand gamma to match out's shape
            out = out * self.gamma

        # 残差连接：将原始输入与输出相加
        return out + x

# ---------------------------------------------
#       3. Window-based Self-Attention
# ---------------------------------------------
class WindowAttention(nn.Module):
    r"""
    基于局部窗口的自注意力，用于 Swin-like Attention
    """
    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None,
                 attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        # 相对位置偏置表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, rpi, mask=None):
        """
        x: (num_windows*b, n, c)
        """
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        # 相对位置偏置
        relative_position_bias = self.relative_position_bias_table[rpi.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------------------------
#       4. Hybrid Attention Block (HAB)
# ---------------------------------------------
class HAB(nn.Module):
    """
    HAB 结合了 W-MSA (Window Multi-head Self-Attention) 和 自定义的 DSA (Dynamic Sparse Attention)。
    """
    def __init__(self,
                 dim,
                 input_resolution,
                 num_heads,
                 window_size=7,
                 shift_size=0,
                 compress_ratio=3,
                 squeeze_factor=30,
                 conv_scale=0.01,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, 'shift_size must in 0-window_size'

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim,
            window_size=to_2tuple(self.window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop)

        self.conv_scale = conv_scale
        self.conv_block = DSA(dim, num_heads, qkv_bias)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.SAIM = SAIM(dim, bias=qkv_bias)

    def forward(self, x, x_size, rpi_sa, attn_mask):
        h, w = x_size
        b, _, c = x.shape

        shortcut = x
        x = self.norm1(x)
        x = x.view(b, h, w, c)

        # 先经过 DSA 分支
        conv_x = self.conv_block(x.permute(0, 3, 1, 2))
        conv_x = conv_x.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)

        # W-MSA / SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)

        attn_windows = self.attn(x_windows, rpi=rpi_sa, mask=attn_mask)

        # 合并窗口
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, c)
        shifted_x = window_reverse(attn_windows, self.window_size, h, w)

        if self.shift_size > 0:
            attn_x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            attn_x = shifted_x

        attn_x = attn_x.view(b, h * w, c)

        # 4) Residual: (attn_x + conv_x)
        x = shortcut + self.drop_path(attn_x) + conv_x * self.conv_scale

        # 5) MSF 取代原 Mlp
        #    需要先恢复 (B, H, W, C) -> (B, C, H, W)，再 forward -> (B, C, H, W) -> 还原 (B, H*W, C)
        x2 = self.norm2(x)
        x2 = x2.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()  # -> B, C, H, W
        x2 = self.SAIM(x2)
        x2 = x2.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)
        x = x + self.drop_path(x2)

        return x




# ---------------------------------------------
#       6. Attention Blocks
# ---------------------------------------------
class AttenBlocks(nn.Module):
    """
    一个 RHAG 的堆叠。包括多个 HAB + 一个 (改进后的) MultiScaleOCAB。
    """
    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads,
                 window_size,
                 compress_ratio,
                 squeeze_factor,
                 conv_scale,
                 overlap_ratio,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # 多个 HAB
        self.blocks = nn.ModuleList([
            HAB(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                compress_ratio=compress_ratio,
                squeeze_factor=squeeze_factor,
                conv_scale=conv_scale,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer) for i in range(depth)
        ])


        # 下采样
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size, params):
        for blk in self.blocks:
            x = blk(x, x_size, params['rpi_sa'], params['attn_mask'])


        if self.downsample is not None:
            x = self.downsample(x)
        return x


# ---------------------------------------------
#       7. RHAG (Residual Hybrid Attention Group)
# ---------------------------------------------
class RHAG(nn.Module):
    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads,
                 window_size,
                 compress_ratio,
                 squeeze_factor,
                 conv_scale,
                 overlap_ratio,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=None,
                 use_checkpoint=False,
                 img_size=224,
                 patch_size=4,
                 resi_connection='1conv'):
        super(RHAG, self).__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = AttenBlocks(
            dim=dim,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            compress_ratio=compress_ratio,
            squeeze_factor=squeeze_factor,
            conv_scale=conv_scale,
            overlap_ratio=overlap_ratio,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=downsample,
            use_checkpoint=use_checkpoint)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == 'identity':
            self.conv = nn.Identity()

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size, params):
        return self.patch_embed(
            self.conv(
                self.patch_unembed(self.residual_group(x, x_size, params), x_size))) + x


# ---------------------------------------------
#       8. 上采样模块 (PixelShuffle)
# ---------------------------------------------
class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. ')
        super(Upsample, self).__init__(*m)


# ---------------------------------------------
#       9. 整体的 CAPSR 网络结构
# ---------------------------------------------
@ARCH_REGISTRY.register()
class CAPSR(nn.Module):
    r"""
    结合 HAB + MultiScaleOCAB + DSA 的超分网络
    """
    def __init__(self,
                 img_size=64,
                 patch_size=1,
                 in_chans=3,
                 embed_dim=180,
                 depths=(6, 6, 6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6, 6, 6),
                 window_size=8,
                 compress_ratio=3,
                 squeeze_factor=30,
                 conv_scale=0.01,
                 overlap_ratio=0.5,
                 mlp_ratio=2.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 upscale=4,
                 img_range=1.,
                 upsampler='pixelshuffle',
                 resi_connection='1conv',
                 **kwargs):
        super(CAPSR, self).__init__()

        self.window_size = window_size
        self.shift_size = window_size // 2
        self.overlap_ratio = overlap_ratio

        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64
        self.img_range = img_range
        self.upscale = upscale
        self.upsampler = upsampler

        # 计算相对位置索引
        relative_position_index_SA = self.calculate_rpi_sa()
        relative_position_index_OCA = self.calculate_rpi_oca()
        self.register_buffer('relative_position_index_SA', relative_position_index_SA)
        self.register_buffer('relative_position_index_OCA', relative_position_index_OCA)

        # 1) shallow feature
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # 2) deep feature
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=embed_dim,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 构建多个 RHAG
        self.layers = nn.ModuleList()
        start = 0
        for i_layer in range(self.num_layers):
            end = start + depths[i_layer]
            layer = RHAG(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                compress_ratio=compress_ratio,
                squeeze_factor=squeeze_factor,
                conv_scale=conv_scale,
                overlap_ratio=overlap_ratio,
                mlp_ratio=self.mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size,
                patch_size=patch_size,
                resi_connection=resi_connection)
            start = end
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)

        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == 'identity':
            self.conv_after_body = nn.Identity()

        # 3) 重建 + 上采样
        if self.upsampler == 'pixelshuffle':
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1), nn.LeakyReLU(inplace=True))
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def calculate_rpi_sa(self):
        # 计算 W-MSA 的相对位置索引
        coords_h = torch.arange(self.window_size)
        coords_w = torch.arange(self.window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size - 1
        relative_coords[:, :, 1] += self.window_size - 1
        relative_coords[:, :, 0] *= 2 * self.window_size - 1
        relative_position_index = relative_coords.sum(-1)
        return relative_position_index

    def calculate_rpi_oca(self):
        # 计算 Overlapping Cross-Attention 的相对位置索引 (取最大可能窗口)
        window_size_ori = self.window_size
        # 这里默认 overlap_ratio 不超过 0.5，所以最大窗口 = ws + int(0.5 * ws) = 1.5 * ws
        window_size_ext = self.window_size + int(0.5 * self.window_size)

        coords_h = torch.arange(window_size_ori)
        coords_w = torch.arange(window_size_ori)
        coords_ori = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_ori_flatten = torch.flatten(coords_ori, 1)

        coords_h = torch.arange(window_size_ext)
        coords_w = torch.arange(window_size_ext)
        coords_ext = torch.stack(torch.meshgrid([coords_h, coords_w]))
        coords_ext_flatten = torch.flatten(coords_ext, 1)

        relative_coords = coords_ext_flatten[:, None, :] - coords_ori_flatten[:, :, None]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()

        relative_coords[:, :, 0] += window_size_ori - window_size_ext + 1
        relative_coords[:, :, 1] += window_size_ori - window_size_ext + 1
        relative_coords[:, :, 0] *= window_size_ori + window_size_ext - 1
        relative_position_index = relative_coords.sum(-1)
        return relative_position_index

    def calculate_mask(self, x_size):
        # 计算 SW-MSA 的 mask
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        attn_mask = self.calculate_mask(x_size).to(x.device)
        params = {
            'attn_mask': attn_mask,
            'rpi_sa': self.relative_position_index_SA,
            'rpi_oca': self.relative_position_index_OCA
        }

        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x, x_size, params)

        x = self.norm(x)
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, x):
        # 1) Shallow
        x = self.conv_first(x)

        # 2) Deep
        x = self.conv_after_body(self.forward_features(x)) + x

        # 3) 重建
        if self.upsampler == 'pixelshuffle':
            x = self.conv_before_upsample(x)
            x = self.upsample(x)
            x = self.conv_last(x)

        return x


# ---------------------------------------------
#       10. 测试示例
# ---------------------------------------------
if __name__ == '__main__':
    input = torch.rand(1, 3, 64, 64).cuda()
    model = CAPSR().cuda()
    flops, params = profile(model, inputs=(input,))
    print("Param: {:.2f} M".format(params/1e6))
    print("FLOPs: {:.2f} G".format(flops/1e9))

    output = model(input)
    print('Output shape:', output.shape)
