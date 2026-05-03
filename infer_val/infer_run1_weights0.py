from __future__ import absolute_import, division, print_function

import os
import sys

import torch


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import networks  # noqa: E402
try:
    from .infer_val_magma import run_inference  # noqa: E402
except ImportError:
    from infer_val_magma import run_inference  # noqa: E402


WEIGHTS_DIR = "/home/yxy/lgw/Lite-Mono-o/all_run/run1/models/weights_0"
OUTPUT_DIR = "/home/yxy/lgw/Lite-Mono-o/infer_val/output/run1"
MODEL = "lite-mono"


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
        outputs = depth_decoder(encoder(input_color))
        return outputs[("disp", 0)]

    run_inference(predict_disp, feed_height, feed_width, device, OUTPUT_DIR)


if __name__ == "__main__":
    main()
