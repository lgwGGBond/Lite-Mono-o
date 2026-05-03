from __future__ import absolute_import, division, print_function

import os
import sys

import torch


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import networks  # noqa: E402
from setting.layers import disp_to_depth  # noqa: E402
try:
    from .eval_median import run_eval  # noqa: E402
except ImportError:
    from eval_median import run_eval  # noqa: E402


WEIGHTS_DIR = "/home/yxy/lgw/Lite-Mono-o/all_run/run2/models/weights_8"
MODEL = "lite-mono-8m"
MIN_DEPTH = 0.1
MAX_DEPTH = 100.0


def select_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if key in {"height", "width", "use_stereo", "epoch", "global_step"}:
            continue
        cleaned[key[7:] if key.startswith("module.") else key] = value
    return cleaned


def main():
    device = select_device()
    print("-> Using device: {}".format(device))
    print("-> Loading weights from {}".format(WEIGHTS_DIR))

    encoder_path = os.path.join(WEIGHTS_DIR, "encoder.pth")
    decoder_path = os.path.join(WEIGHTS_DIR, "depth.pth")
    encoder_dict = torch.load(encoder_path, map_location=device)
    decoder_dict = torch.load(decoder_path, map_location=device)

    feed_height = encoder_dict["height"]
    feed_width = encoder_dict["width"]

    encoder = networks.LiteMono(model=MODEL, height=feed_height, width=feed_width)
    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))

    encoder.load_state_dict(clean_state_dict(encoder_dict), strict=True)
    depth_decoder.load_state_dict(clean_state_dict(decoder_dict), strict=True)

    encoder.to(device).eval()
    depth_decoder.to(device).eval()

    def predict_disp(input_color):
        output = depth_decoder(encoder(input_color))
        pred_disp, _ = disp_to_depth(output[("disp", 0)], MIN_DEPTH, MAX_DEPTH)
        return pred_disp

    run_eval(predict_disp, feed_height, feed_width, device)


if __name__ == "__main__":
    main()
