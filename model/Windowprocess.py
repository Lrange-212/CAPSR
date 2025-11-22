def window_partition(x, window_size):
    """
    将输入特征图划分为多个窗口。

    Args:
        x (torch.Tensor): 输入特征，形状为 [B, H, W, C]
        window_size (int): 窗口大小

    Returns:
        torch.Tensor: 划分后的窗口，形状为 [num_windows * B, window_size, window_size, C]
    """
    b, h, w, c = x.shape
    # 重塑并划分窗口
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
    return windows


def window_reverse(windows, window_size, h, w):
    """
    将划分后的窗口还原为原始的特征图。

    Args:
        windows (torch.Tensor): 划分后的窗口，形状为 [num_windows * B, window_size, window_size, C]
        window_size (int): 窗口大小
        h (int): 特征图的高度
        w (int): 特征图的宽度

    Returns:
        torch.Tensor: 还原后的特征图，形状为 [B, H, W, C]
    """
    # 计算批次数
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    # 重塑并还原特征图
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x