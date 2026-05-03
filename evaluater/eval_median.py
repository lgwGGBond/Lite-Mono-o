from __future__ import absolute_import, division, print_function

import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


RGB_DIR = "/home/yxy/lgw/val_rgb/first_img/rgb"
GT_DIR = "/home/yxy/lgw/val_rgb/first_img/depth_gt"
MASK_MIN = 1.0
MASK_MAX = 1.2
MIN_DEPTH_METRIC = 1e-3
MAX_DEPTH_METRIC = 80.0


cv2.setNumThreads(0)


class EvalImageDataset(Dataset):
    def __init__(self, image_files, height, width):
        self.image_files = image_files
        self.transform = transforms.Compose(
            [
                transforms.Resize((height, width), interpolation=Image.LANCZOS),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image = Image.open(self.image_files[index]).convert("RGB")
        return {("color", 0, 0): self.transform(image)}


def collect_eval_files(rgb_dir=RGB_DIR, gt_dir=GT_DIR):
    rgb_patterns = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    rgb_files = []
    for pattern in rgb_patterns:
        rgb_files.extend(glob.glob(os.path.join(rgb_dir, pattern)))
    rgb_files = sorted(set(rgb_files))
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.png")))

    if not rgb_files:
        raise RuntimeError("No RGB images found in {}".format(rgb_dir))
    if len(rgb_files) != len(gt_files):
        raise RuntimeError(
            "RGB/GT count mismatch: {} RGB files vs {} GT files".format(
                len(rgb_files), len(gt_files)
            )
        )

    rgb_stems = [os.path.splitext(os.path.basename(path))[0] for path in rgb_files]
    gt_stems = [os.path.splitext(os.path.basename(path))[0] for path in gt_files]
    if rgb_stems != gt_stems:
        raise RuntimeError("RGB and GT filenames do not align after sorting")

    return rgb_files, gt_files


def compute_errors(gt, pred):
    thresh = np.maximum(gt / pred, pred / gt)
    a1 = (thresh < 1.05).mean()
    a2 = (thresh < 1.05 ** 2).mean()
    a3 = (thresh < 1.05 ** 3).mean()

    rmse = np.sqrt(((gt - pred) ** 2).mean())
    rmse_log = np.sqrt(((np.log(gt) - np.log(pred)) ** 2).mean())
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3


def _as_batched_disparity(pred_disp):
    if isinstance(pred_disp, torch.Tensor):
        pred_disp = pred_disp.detach().cpu().float().numpy()
    else:
        pred_disp = np.asarray(pred_disp, dtype=np.float32)

    if pred_disp.ndim == 4 and pred_disp.shape[1] == 1:
        pred_disp = pred_disp[:, 0]
    if pred_disp.ndim != 3:
        raise RuntimeError(
            "predict_disp must return [B,H,W] or [B,1,H,W], got shape {}".format(
                pred_disp.shape
            )
        )
    return pred_disp


def run_eval(predict_disp, feed_height, feed_width, device, batch_size=16, num_workers=4):
    device = torch.device(device)
    rgb_files, gt_files = collect_eval_files()

    dataset = EvalImageDataset(rgb_files, feed_height, feed_width)
    dataloader = DataLoader(
        dataset,
        batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    print("-> Found {} image pairs".format(len(rgb_files)))
    print("-> RGB: {}".format(RGB_DIR))
    print("-> GT : {}".format(GT_DIR))
    print("-> Evaluating at input size {}x{}".format(feed_width, feed_height))

    pred_disps = []
    with torch.no_grad():
        for data in dataloader:
            input_color = data[("color", 0, 0)].to(device)
            pred_disp = _as_batched_disparity(predict_disp(input_color))
            if pred_disp.shape[0] != input_color.shape[0]:
                raise RuntimeError(
                    "predict_disp batch mismatch: returned {}, expected {}".format(
                        pred_disp.shape[0], input_color.shape[0]
                    )
                )
            pred_disps.append(pred_disp)

    pred_disps = np.concatenate(pred_disps, axis=0)

    errors = []
    ratios = []

    for index, pred_disp in enumerate(pred_disps):
        gt_depth = cv2.imread(gt_files[index], -1)
        if gt_depth is None:
            raise RuntimeError("Failed to read GT depth: {}".format(gt_files[index]))
        gt_depth = gt_depth.astype(np.float32) / 1000.0
        gt_height, gt_width = gt_depth.shape[:2]

        pred_disp = cv2.resize(pred_disp, (gt_width, gt_height))
        pred_depth = 1.0 / np.clip(pred_disp, 1e-6, None)

        mask = np.logical_and(gt_depth >= MASK_MIN, gt_depth <= MASK_MAX)
        gt_depth = gt_depth[mask]
        pred_depth = pred_depth[mask]

        if pred_depth.size == 0:
            print(
                "  Warning: image index {} has no valid pixels in [{}, {}], skipping.".format(
                    index, MASK_MIN, MASK_MAX
                )
            )
            continue

        ratio = np.median(gt_depth) / np.median(pred_depth)
        ratios.append(ratio)
        pred_depth *= ratio
        pred_depth = np.clip(pred_depth, MIN_DEPTH_METRIC, MAX_DEPTH_METRIC)

        errors.append(compute_errors(gt_depth, pred_depth))

    if not errors:
        raise RuntimeError("No valid samples were evaluated")

    ratios = np.array(ratios)
    med = np.median(ratios)
    print(" Scaling ratios | med: {:0.3f} | std: {:0.3f}".format(med, np.std(ratios / med)))

    mean_errors = np.array(errors).mean(0)
    print(
        "\n  "
        + ("{:>12} | " * 7).format(
            "abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"
        )
    )
    print(("&{: 12.6f}  " * 7).format(*mean_errors.tolist()) + "\\\\")
    print("\n-> Done!")

    return mean_errors
