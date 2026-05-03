from __future__ import absolute_import, division, print_function

import glob
import os

import matplotlib as mpl
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


RGB_DIR = "/home/yxy/lgw/val_rgb/first_img/rgb"


def collect_rgb_files(rgb_dir=RGB_DIR):
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(rgb_dir, pattern)))
    files = sorted(set(files))
    if not files:
        raise RuntimeError("No RGB images found in {}".format(rgb_dir))
    return files


def get_adaptive_limit_mad(disp):
    vmin = np.percentile(disp, 2)
    vmax = np.percentile(disp, 98)
    if vmax <= vmin:
        vmin = float(disp.min())
        vmax = float(disp.max())
    if vmax <= vmin:
        vmax = vmin + 1e-6
    return vmin, vmax

    # MAD adaptive range. Uncomment this block and comment the percentile block
    # above if you want a median-centered robust display range.
    # median = np.median(disp)
    # mad = np.median(np.abs(disp - median))
    # sigma = 1.4826 * mad
    #
    # vmin = max(median - 4.0 * sigma, 0.0)
    # vmax = median + 4.0 * sigma
    # if vmax <= vmin:
    #     vmin = float(disp.min())
    #     vmax = float(disp.max())
    # if vmax <= vmin:
    #     vmax = vmin + 1e-6
    # return vmin, vmax


def as_disp_tensor(pred_disp, device):
    if isinstance(pred_disp, np.ndarray):
        pred_disp = torch.from_numpy(pred_disp)
    if not isinstance(pred_disp, torch.Tensor):
        raise RuntimeError("predict_disp must return torch.Tensor or numpy.ndarray")

    pred_disp = pred_disp.to(device=device, dtype=torch.float32)
    if pred_disp.ndim == 2:
        pred_disp = pred_disp.unsqueeze(0).unsqueeze(0)
    elif pred_disp.ndim == 3:
        pred_disp = pred_disp.unsqueeze(1)
    elif pred_disp.ndim == 4 and pred_disp.shape[1] == 1:
        pass
    else:
        raise RuntimeError(
            "predict_disp must return [H,W], [B,H,W], or [B,1,H,W], got {}".format(
                tuple(pred_disp.shape)
            )
        )

    if pred_disp.shape[0] != 1:
        raise RuntimeError("run_inference expects one image at a time, got batch {}".format(pred_disp.shape[0]))
    return pred_disp


def save_magma_disp(disp, output_path):
    vmin, vmax = get_adaptive_limit_mad(disp)
    normalizer = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    mapper = cm.ScalarMappable(norm=normalizer, cmap="magma")
    image = (mapper.to_rgba(disp)[:, :, :3] * 255).astype(np.uint8)
    Image.fromarray(image).save(output_path)


def run_inference(predict_disp, feed_height, feed_width, device, output_dir):
    device = torch.device(device)
    os.makedirs(output_dir, exist_ok=True)
    rgb_files = collect_rgb_files()
    to_tensor = transforms.ToTensor()

    print("-> Found {} RGB images".format(len(rgb_files)))
    print("-> RGB: {}".format(RGB_DIR))
    print("-> Output: {}".format(output_dir))
    print("-> Input size: {}x{}".format(feed_width, feed_height))

    with torch.no_grad():
        for index, rgb_path in enumerate(rgb_files, start=1):
            base_name = os.path.splitext(os.path.basename(rgb_path))[0]
            image = Image.open(rgb_path).convert("RGB")
            original_width, original_height = image.size

            input_image = image.resize((feed_width, feed_height), Image.LANCZOS)
            input_color = to_tensor(input_image).unsqueeze(0).to(device)

            pred_disp = as_disp_tensor(predict_disp(input_color), device)
            pred_disp = torch.nn.functional.interpolate(
                pred_disp,
                (original_height, original_width),
                mode="bilinear",
                align_corners=False,
            )
            disp_np = pred_disp.squeeze().detach().cpu().numpy()

            output_path = os.path.join(output_dir, "{}_disp.png".format(base_name))
            save_magma_disp(disp_np, output_path)
            print("   [{}/{}] saved {}".format(index, len(rgb_files), output_path))

    print("-> Done!")
