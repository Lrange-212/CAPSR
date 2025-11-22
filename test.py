from __future__ import print_function
import argparse
import os
import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from os import listdir
import math
# from model_archs.TTST import TTST as net
# from model_archs.swinir_arch import SwinIR as net
# from model_archs.hsenet import HSENET as net
# from model_archs.transenet import TransENet as net
# from model_archs.hat_arch import HAT as net
# from model.CAPSR import CAPSR as net
# from model_archs.edsr import EDSR as net
# from model_archs.rcan import RCAN as net
# from model_archs.han import HAN as net
from model_archs.nlsn import NLSN as net
# from model_archs.haunet import HAUNet as net
# from model_archs.models.TTST_DTK import TTST_DTK as net
from model.CAPSR_av import CAPSR as net
from model_archs.srcnn import SRCNN as net
# from model.CAPSR_SAIM import CAPSR as net
# from model.DTK import TTST_DTK as net
import glob
import numpy as np
import socket
import time
from PIL import Image
import rasterio
from rasterio.transform import Affine

# Test settings
parser = argparse.ArgumentParser(description='PyTorch Super Resolution Example')
parser.add_argument('--upscale_factor', type=int, default=4, help="super resolution upscale factor")
parser.add_argument('--testBatchSize', type=int, default=1, help='training batch size')
parser.add_argument('--gpu_mode', type=bool, default=True)
parser.add_argument('--threads', type=int, default=0, help='number of threads for data loader to use')
parser.add_argument('--seed', type=int, default=7, help='random seed to use. Default=7')
parser.add_argument('--gpus', default=1, type=int, help='number of gpu')

parser.add_argument('--input_image', type=str, default=r'D:\project\TTST-main\dataset\img\JM\1.tif',
                    help='Path to the input large remote sensing image')
parser.add_argument('--model_type', type=str, default='SRCNN')
parser.add_argument('--pretrained_sr', default=r'D:\project\TTST-main\weight\SAIM\CAPSR_SAIM_epoch_100.pth',
                    help='sr pretrained base model')
parser.add_argument('--save_folder', default=r'D:\project\TTST-main\results\CAPSR_SAIM\JM', help='Location to save results')

opt = parser.parse_args()
gpus_list = list(range(opt.gpus))
hostname = str(socket.gethostname())
cudnn.benchmark = True
cuda = opt.gpu_mode
print(opt)

current_time = time.strftime("%Y%m%d_%H-%M-%S")
opt.save_folder = os.path.join(opt.save_folder, current_time)

if not os.path.exists(opt.save_folder):
    os.makedirs(opt.save_folder)

# Transformation: Convert PIL image to tensor
transform = transforms.Compose([
    transforms.ToTensor(),
])


def print_network(net):
    num_params = 0
    for param in net.parameters():
        num_params += param.numel()
    print(net)
    print('Total number of parameters: {:.2f} M'.format(num_params / 1e6))


torch.manual_seed(opt.seed)
if opt.gpu_mode:
    torch.cuda.manual_seed(opt.seed)
device = torch.device('cuda:0' if opt.gpu_mode else 'cpu')

print('===> Building model ', opt.model_type)
model = net()
model = torch.nn.DataParallel(model, device_ids=gpus_list)
print('---------- Networks architecture -------------')
print_network(model)
model = model.to(device)

# Load pretrained model
model_name = os.path.join(opt.pretrained_sr)
if os.path.exists(model_name):
    model.load_state_dict(torch.load(model_name, map_location=device))
    print('Pre-trained SR model is loaded.')
else:
    print('No pre-trained model found!')


def extract_patches(image, patch_size=64, overlap=13):
    """
    从输入图像中提取重叠的补丁。
    """
    img_width, img_height = image.size
    patches = []
    positions = []

    stride = patch_size - overlap
    for i in range(0, img_height, stride):
        for j in range(0, img_width, stride):
            box = (j, i, j + patch_size, i + patch_size)
            patch = image.crop(box)

            # 处理边界条件，通过调整大小进行填充
            if patch.size[0] != patch_size or patch.size[1] != patch_size:
                patch = patch.resize((patch_size, patch_size), Image.BICUBIC)
            patches.append(patch)
            positions.append((j, i))
    return patches, positions


def reconstruct_image(patches, positions, original_size, patch_size=64, upscale_factor=4, overlap=7):
    """
    使用NumPy数组通过适当的加权融合重建高分辨率大图像。
    """
    upscale_patch_size = patch_size * upscale_factor
    upscale_overlap = overlap * upscale_factor
    stride = upscale_patch_size - upscale_overlap

    # 计算高分辨率图像的尺寸
    hr_width = original_size[0] * upscale_factor
    hr_height = original_size[1] * upscale_factor

    # 初始化累加图像和权重图像
    reconstructed = np.zeros((hr_height, hr_width, 3), dtype=np.float32)
    weight = np.zeros((hr_height, hr_width, 3), dtype=np.float32)

    for patch, (j, i) in zip(patches, positions):
        # patch 已经是高分辨率的 NumPy 数组，不需要再 resize
        up_patch_np = patch.astype(np.float32)

        # 计算放大后的位置
        x = j * upscale_factor
        y = i * upscale_factor

        # 确保不会超出边界
        x_end = min(x + upscale_patch_size, hr_width)
        y_end = min(y + upscale_patch_size, hr_height)

        # 裁剪补丁以适应边界
        up_patch_np = up_patch_np[:y_end - y, :x_end - x, :]

        # 创建权重（这里简单使用全1，可以根据需要调整）
        patch_weight = np.ones_like(up_patch_np, dtype=np.float32)

        # 累加像素值和权重
        reconstructed[y:y_end, x:x_end, :] += up_patch_np
        weight[y:y_end, x:x_end, :] += patch_weight

    # 防止除以零
    weight[weight == 0] = 1.0

    # 计算最终图像
    reconstructed /= weight
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)

    return reconstructed


def eval_large_image(input_image_path, model, transform, device, save_folder, patch_size=64, overlap=7,
                     upscale_factor=4):
    """
    处理大图像，通过分割成补丁、应用超分辨率、然后重建。
    同时保留空间参考信息。
    """
    print('===> 加载输入影像')

    # 使用 rasterio 打开影像以获取空间参考信息
    with rasterio.open(input_image_path) as src:
        original_meta = src.meta.copy()
        image_data = src.read([1, 2, 3])  # 假设影像有3个波段(RGB)
        original_size = (src.width, src.height)
        transform_orig = src.transform
        crs = src.crs

    # 转换为 PIL Image 以便处理
    image = Image.fromarray(np.transpose(image_data, (1, 2, 0)))

    print('===> 提取补丁')
    patches, positions = extract_patches(image, patch_size=patch_size, overlap=overlap)

    sr_patches = []
    print('===> 开始对补丁进行超分辨率处理')
    for idx, patch in enumerate(patches):
        lr = transform(patch).unsqueeze(0).to(device)
        with torch.no_grad():
            t0 = time.time()
            sr = model(lr)
            t1 = time.time()
        sr = sr.cpu().squeeze(0).clamp(0, 1).numpy()
        sr = np.transpose(sr, (1, 2, 0)) * 255.0
        sr = sr.clip(0, 255).astype(np.uint8)
        sr_patches.append(sr)

        # 保存单个超分辨率补丁
        save_patch_path = os.path.join(save_folder, f'{idx + 1}.tif')
        Image.fromarray(sr).save(save_patch_path)
        print(f"处理补丁 {idx + 1}/{len(patches)} || 计时: {t1 - t0:.4f} 秒. 保存到: {save_patch_path}")

    print('===> 重建高分辨率影像')
    reconstructed = reconstruct_image(sr_patches, positions, original_size, patch_size, upscale_factor, overlap)

    # 调整仿射变换以反映放大因子
    transform_new = Affine(
        transform_orig.a / upscale_factor,
        transform_orig.b,
        transform_orig.c,
        transform_orig.d,
        transform_orig.e / upscale_factor,
        transform_orig.f
    )

    # 更新元数据
    new_meta = original_meta.copy()
    new_meta.update({
        "height": reconstructed.shape[0],
        "width": reconstructed.shape[1],
        "transform": transform_new,
        "crs": crs,
        "count": 3,  # 假设是RGB
        "dtype": rasterio.uint8
    })

    # 转换为 NumPy 数组并调整形状为 (bands, height, width)
    reconstructed_np = np.transpose(reconstructed, (2, 0, 1))

    # 保存重建后的影像，保留空间参考信息
    recon_path = os.path.join(save_folder, 'reconduct.tif')
    with rasterio.open(recon_path, 'w', **new_meta) as dst:
        dst.write(reconstructed_np)
    print(f'重建后的影像已保存到: {recon_path}')


if __name__ == '__main__':
    # 确保保存文件夹存在
    if not os.path.exists(opt.save_folder):
        os.makedirs(opt.save_folder)

    # 处理大输入影像
    eval_large_image(
        input_image_path=opt.input_image,
        model=model,
        transform=transform,
        device=device,
        save_folder=opt.save_folder,
        patch_size=512,
        overlap=5,  # 128的10%约为13
        upscale_factor=opt.upscale_factor
    )
