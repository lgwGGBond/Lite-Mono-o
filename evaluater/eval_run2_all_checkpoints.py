from __future__ import absolute_import, division, print_function

import csv
import os
import re
import sys
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

import networks  # noqa: E402
from setting.layers import disp_to_depth  # noqa: E402
try:
    from .eval_median import GT_DIR, MASK_MAX, MASK_MIN, RGB_DIR, run_eval  # noqa: E402
except ImportError:
    from eval_median import GT_DIR, MASK_MAX, MASK_MIN, RGB_DIR, run_eval  # noqa: E402


RUN_NAME = "run2"
MODEL = "lite-mono-8m"
MIN_DEPTH = 0.1
MAX_DEPTH = 100.0
MODELS_DIR = os.path.join(PROJECT_DIR, "all_run", RUN_NAME, "models")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "evaluater", "eva_output", RUN_NAME)
TRAINING_RUNS_MD = os.path.join(PROJECT_DIR, "all_run", "training_runs.md")
START_MARKER = "<!-- run2_eval_median:start -->"
END_MARKER = "<!-- run2_eval_median:end -->"
METRIC_NAMES = ["abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"]


def select_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if key in {"height", "width", "use_stereo", "epoch", "global_step"}:
            continue
        cleaned[key[7:] if key.startswith("module.") else key] = value
    return cleaned


def parse_epoch(checkpoint_name):
    match = re.match(r"^weights_(\d+)$", checkpoint_name)
    if match is None:
        raise RuntimeError("Unexpected checkpoint directory name: {}".format(checkpoint_name))
    return int(match.group(1))


def discover_checkpoints():
    checkpoints = []
    for name in os.listdir(MODELS_DIR):
        path = os.path.join(MODELS_DIR, name)
        if not os.path.isdir(path) or not name.startswith("weights_"):
            continue
        epoch = parse_epoch(name)
        encoder_path = os.path.join(path, "encoder.pth")
        decoder_path = os.path.join(path, "depth.pth")
        if not os.path.isfile(encoder_path) or not os.path.isfile(decoder_path):
            raise RuntimeError("Missing encoder.pth or depth.pth in {}".format(path))
        checkpoints.append((epoch, name, path))

    if not checkpoints:
        raise RuntimeError("No weights_* checkpoints found in {}".format(MODELS_DIR))

    return sorted(checkpoints, key=lambda item: item[0])


def load_predictor(checkpoint_dir, device):
    encoder_path = os.path.join(checkpoint_dir, "encoder.pth")
    decoder_path = os.path.join(checkpoint_dir, "depth.pth")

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

    return predict_disp, feed_height, feed_width, encoder, depth_decoder


def write_csv(rows, path):
    with open(path, "w", newline="") as csv_file:
        fieldnames = ["checkpoint", "epoch"] + METRIC_NAMES
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_metric(value):
    return "{:.6f}".format(float(value))


def make_markdown_table(rows):
    lines = []
    headers = ["checkpoint", "epoch"] + METRIC_NAMES
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        values = [row["checkpoint"], str(row["epoch"])]
        values.extend(format_metric(row[name]) for name in METRIC_NAMES)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_markdown_table(rows, path):
    with open(path, "w") as md_file:
        md_file.write("# run2 median evaluation\n\n")
        md_file.write(make_markdown_table(rows))
        md_file.write("\n")


def write_rmse_plot(rows, path):
    epochs = [row["epoch"] for row in rows]
    rmses = [row["rmse"] for row in rows]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, rmses, marker="o", linewidth=1.5, markersize=3)
    plt.xlabel("checkpoint epoch")
    plt.ylabel("rmse")
    plt.title("run2 median evaluation RMSE")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def update_training_runs(rows, best_row, metrics_md_path, metrics_csv_path, plot_path):
    table = make_markdown_table(rows)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    block = "\n".join(
        [
            START_MARKER,
            "",
            "## run2 Median Evaluation",
            "",
            "| Item | Value |",
            "|---|---|",
            "| Evaluated at | `{}` |".format(timestamp),
            "| RGB directory | `{}` |".format(RGB_DIR),
            "| GT directory | `{}` |".format(GT_DIR),
            "| Mask range | `{:.1f}` to `{:.1f}` meters |".format(MASK_MIN, MASK_MAX),
            "| Output directory | `evaluater/eva_output/run2` |",
            "| Metrics CSV | `{}` |".format(os.path.relpath(metrics_csv_path, PROJECT_DIR)),
            "| Metrics table | `{}` |".format(os.path.relpath(metrics_md_path, PROJECT_DIR)),
            "| RMSE plot | `{}` |".format(os.path.relpath(plot_path, PROJECT_DIR)),
            "| Best checkpoint by RMSE | `{}` |".format(best_row["checkpoint"]),
            "| Best RMSE | `{}` |".format(format_metric(best_row["rmse"])),
            "",
            table,
            "",
            END_MARKER,
            "",
        ]
    )

    with open(TRAINING_RUNS_MD, "r") as md_file:
        content = md_file.read()

    if START_MARKER in content and END_MARKER in content:
        pattern = re.compile(
            re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER) + r"\n?",
            flags=re.DOTALL,
        )
        content = pattern.sub(block, content)
    else:
        content = content.rstrip() + "\n\n" + block

    with open(TRAINING_RUNS_MD, "w") as md_file:
        md_file.write(content)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log_path = os.path.join(OUTPUT_DIR, "eval_log.txt")
    metrics_csv_path = os.path.join(OUTPUT_DIR, "metrics.csv")
    metrics_md_path = os.path.join(OUTPUT_DIR, "metrics.md")
    plot_path = os.path.join(OUTPUT_DIR, "rmse_curve.png")

    device = select_device()
    checkpoints = discover_checkpoints()
    rows = []

    with open(log_path, "w") as log_file:
        def log(message):
            print(message)
            log_file.write(message + "\n")
            log_file.flush()

        log("run2 batch median evaluation")
        log("device: {}".format(device))
        log("checkpoints: {}".format(len(checkpoints)))
        log("output: {}".format(OUTPUT_DIR))

        for index, (epoch, checkpoint_name, checkpoint_dir) in enumerate(checkpoints, start=1):
            log("")
            log("[{}/{}] evaluating {}".format(index, len(checkpoints), checkpoint_name))
            try:
                predict_disp, feed_height, feed_width, encoder, depth_decoder = load_predictor(
                    checkpoint_dir, device
                )
                metrics = run_eval(predict_disp, feed_height, feed_width, device)
            except Exception as exc:
                log("FAILED {}: {}".format(checkpoint_name, exc))
                raise
            finally:
                if "encoder" in locals():
                    del encoder
                if "depth_decoder" in locals():
                    del depth_decoder
                if "predict_disp" in locals():
                    del predict_disp
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            row = {"checkpoint": checkpoint_name, "epoch": epoch}
            for metric_name, value in zip(METRIC_NAMES, metrics.tolist()):
                row[metric_name] = float(value)
            rows.append(row)
            log(
                "{} done | rmse={} | abs_rel={}".format(
                    checkpoint_name, format_metric(row["rmse"]), format_metric(row["abs_rel"])
                )
            )

        best_row = min(rows, key=lambda row: row["rmse"])
        write_csv(rows, metrics_csv_path)
        write_markdown_table(rows, metrics_md_path)
        write_rmse_plot(rows, plot_path)
        update_training_runs(rows, best_row, metrics_md_path, metrics_csv_path, plot_path)

        log("")
        log("best checkpoint: {}".format(best_row["checkpoint"]))
        log("best rmse: {}".format(format_metric(best_row["rmse"])))
        log("metrics csv: {}".format(metrics_csv_path))
        log("metrics md: {}".format(metrics_md_path))
        log("rmse plot: {}".format(plot_path))
        log("updated: {}".format(TRAINING_RUNS_MD))


if __name__ == "__main__":
    main()
