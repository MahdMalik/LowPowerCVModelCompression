
#!/usr/bin/env python3
"""
Run the MediaPipe hand-landmark TFLite model on one evaluation image, then
compare its Identity output with the corresponding verifier JSON entry.

By default, sample index 10 (the 11th image/label) is evaluated.

Expected:
  model input:  [1, 224, 224, 3], RGB float32 in [0, 1]
  Identity:     42 values (x0, y0, x1, y1, ..., x20, y20) -> [21, 2]
  labels JSON:  [N, 21, 2]

IMPORTANT:
Both model Identity X/Y and JSON ground-truth X/Y are already in
224x224 model-input pixel coordinates (0-224).

No coordinate normalization or rescaling is performed.

The model is the pruned X/Y-only benchmark model: it has no Z output,
so only image-space X/Y coordinates exist and are evaluated.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def load_landmarks(path, name):
    with open(path, "r", encoding="utf-8") as f:
        arr = np.asarray(json.load(f), dtype=np.float32)

    if arr.ndim != 3 or arr.shape[1:] != (21, 2):
        raise ValueError(
            f"{name} must have shape [N, 21, 2]; received {arr.shape}"
        )

    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

    return arr


def locate_image(explicit_image, image_dir, index):
    if explicit_image:
        path = Path(explicit_image)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        return path

    if not image_dir:
        raise ValueError("Provide --image or --image-dir.")

    directory = Path(image_dir)

    for stem in (
        f"{index:08d}", f"{index + 1:08d}",
        str(index), str(index + 1)
    ):
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            candidate = directory / f"{stem}{ext}"
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"No image found for sample index {index} in {directory}. "
        "Specify its exact path with --image."
    )


def create_interpreter(model_path):
    try:
        from tflite_runtime.interpreter import Interpreter
        interpreter = Interpreter(model_path=str(model_path))
    except ImportError:
        try:
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path=str(model_path))
        except ImportError as exc:
            raise ImportError(
                "Install a TFLite interpreter first. Try "
                "`python -m pip install tflite-runtime`; if unavailable "
                "for your Python version, install TensorFlow."
            ) from exc

    interpreter.allocate_tensors()
    return interpreter


def run_model(model_path, image_path):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Image loading requires Pillow: "
            "python -m pip install Pillow"
        ) from exc

    interpreter = create_interpreter(model_path)

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if len(input_details) != 1:
        raise ValueError(
            f"Expected one model input, found {len(input_details)}."
        )

    inp = input_details[0]
    input_shape = tuple(int(x) for x in inp["shape"])

    if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[-1] != 3:
        raise ValueError(f"Unexpected model input shape: {input_shape}")

    expected_h, expected_w = input_shape[1:3]

    image = Image.open(image_path).convert("RGB")

    if image.size != (expected_w, expected_h):
        raise ValueError(
            f"Image is {image.width}x{image.height}, but model expects "
            f"{expected_w}x{expected_h}. Supply the exact model-input crop."
        )

    x = np.asarray(image, dtype=np.float32) / 255.0
    x = np.expand_dims(x, axis=0)

    dtype = inp["dtype"]

    if np.issubdtype(dtype, np.integer):
        scale, zero_point = inp.get("quantization", (0.0, 0))

        if scale <= 0:
            raise ValueError(
                "Integer input tensor has invalid quantization scale."
            )

        limits = np.iinfo(dtype)
        x = np.clip(
            np.round(x / scale + zero_point),
            limits.min,
            limits.max
        )
        x = x.astype(dtype)
    else:
        x = x.astype(dtype)

    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()

    # Identify Identity by tensor name.
    identity_detail = None

    for detail in output_details:
        name = detail.get("name", "")

        if name.split(":")[0].endswith("Identity") or name == "Identity":
            identity_detail = detail
            break

    if identity_detail is None:
        candidates = []

        for detail in output_details:
            value = interpreter.get_tensor(detail["index"])

            if value.size == 42:
                candidates.append((detail, value))

        if len(candidates) != 1:
            names = [
                d.get("name", "<unnamed>")
                for d in output_details
            ]
            raise ValueError(
                "Could not uniquely identify the 42-value Identity "
                f"output. Model outputs: {names}"
            )

        identity_detail, raw = candidates[0]
    else:
        raw = interpreter.get_tensor(identity_detail["index"])

    if raw.size != 42:
        raise ValueError(
            "Identity output should contain 42 X/Y values "
            f"(X/Y-only benchmark model); got {raw.shape}."
        )

    # An int8-quantized model returns integer values; convert them back
    # to pixel coordinates using the output's quantization parameters.
    if np.issubdtype(raw.dtype, np.integer):
        scale, zero_point = identity_detail.get("quantization", (0.0, 0))

        if scale <= 0:
            raise ValueError(
                "Integer output tensor has invalid quantization scale."
            )

        raw = (raw.astype(np.float32) - zero_point) * scale

    raw = np.asarray(raw, dtype=np.float32).reshape(21, 2)

    return raw, image


def calculate_metrics(pred_xy, gt):
    # Both inputs are already in the same 0-224 pixel coordinate system.
    gt_xy = gt

    palm_size = np.linalg.norm(gt_xy[9] - gt_xy[0])

    if palm_size <= 1e-8:
        raise ValueError(
            "Ground-truth wrist-to-middle-MCP palm size is zero."
        )

    abs_error = np.abs(pred_xy - gt_xy)
    xy_dist = np.linalg.norm(pred_xy - gt_xy, axis=1)
    xy_mae = float(np.mean(abs_error))

    return {
        "2d_mnae_percent": xy_mae / palm_size * 100.0,
        "xy_mae_pixels": xy_mae,
        "x_mae_pixels": float(np.mean(abs_error[:, 0])),
        "y_mae_pixels": float(np.mean(abs_error[:, 1])),
        "xy_mean_landmark_distance_pixels": float(np.mean(xy_dist)),
        "palm_size_pixels": float(palm_size),
    }


def plot_overlay(image, pred, gt, index, output_path):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Plotting requires Matplotlib: "
            "python -m pip install matplotlib"
        ) from exc

    # Coordinates are already in image pixels. No normalization/rescaling.
    pred_xy = pred.copy()
    gt_xy = gt.copy()

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(image)

    for a, b in HAND_CONNECTIONS:
        ax.plot(
            [gt_xy[a, 0], gt_xy[b, 0]],
            [gt_xy[a, 1], gt_xy[b, 1]],
            color="lime",
            linewidth=2,
            label="Ground truth" if (a, b) == HAND_CONNECTIONS[0] else None
        )

        ax.plot(
            [pred_xy[a, 0], pred_xy[b, 0]],
            [pred_xy[a, 1], pred_xy[b, 1]],
            color="red",
            linestyle="--",
            linewidth=2,
            label="Model Identity" if (a, b) == HAND_CONNECTIONS[0] else None
        )

    ax.scatter(gt_xy[:, 0], gt_xy[:, 1], c="lime", s=18)
    ax.scatter(pred_xy[:, 0], pred_xy[:, 1], c="red", s=18)

    ax.set_title(
        f"Sample {index + 1} (JSON element {index + 1})\n"
        "Ground truth = green | Model Identity = red"
    )

    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    ax.axis("off")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")

    print(f"Overlay saved to: {output_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Run a TFLite hand-landmark model and evaluate one sample."
    )

    parser.add_argument(
        "--model",
        default="../models/tflite/benchmark_model.tflite",
        help="Path to the X/Y-only benchmark_model.tflite (42 outputs)."
    )

    parser.add_argument(
        "--labels",
        default="evaluation_mediapipe_relative_rotated.json",
        help="Ground-truth JSON with shape [N,21,2] in 0-224 pixel coordinates."
    )

    parser.add_argument(
        "--image-index",
        type=int,
        default=10,
        help="Zero-based sample index; 10 selects the 11th JSON element."
    )

    parser.add_argument(
        "--image",
        default=None,
        help="Exact 224x224 model-input image."
    )

    parser.add_argument(
        "--image-dir",
        default="evaluation/rgb",
        help="Directory containing sample images."
    )

    parser.add_argument(
        "--plot-output",
        default="landmark_comparison_11th.png",
        help="Output filename for the skeleton overlay."
    )

    args = parser.parse_args()

    model_path = Path(args.model)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"TFLite model not found: {model_path}"
        )

    labels = load_landmarks(args.labels, "Labels")
    index = args.image_index

    if not 0 <= index < len(labels):
        raise IndexError(
            f"Sample index {index} is invalid; valid range is "
            f"0 through {len(labels)-1}."
        )

    image_path = locate_image(args.image, args.image_dir, index)

    raw_prediction, image = run_model(model_path, image_path)

    # Model output and JSON labels are ALREADY in 0-224 pixel coordinates.
    prediction_xy = raw_prediction
    ground_truth = labels[index]

    metrics = calculate_metrics(prediction_xy, ground_truth)

    print("\n========== Single-Image Landmark Evaluation ==========")
    print(f"Model:       {model_path}")
    print(f"Image:       {image_path}")
    print(f"Label item:  {index + 1} (zero-based index {index})")
    print(f"Raw Identity shape: {raw_prediction.shape}")

    np.set_printoptions(
        precision=6,
        suppress=True,
        linewidth=120
    )

    print(
        "\n========== Model Image-Space Output: Identity X/Y [21, 2] =========="
    )
    print("Raw TFLite Identity X/Y (0-224 pixel coordinates):")
    print(prediction_xy)

    print(
        "\n========== JSON Ground Truth [21, 2] =========="
    )
    print(ground_truth)

    print(
        "\n========== Per-Landmark Image-Space Comparison =========="
    )
    print(
        "Columns: landmark | predicted [x,y] | JSON [x,y] | "
        "absolute error [x,y]"
    )

    for landmark_id in range(21):
        error = np.abs(
            prediction_xy[landmark_id] -
            ground_truth[landmark_id]
        )

        print(
            f"{landmark_id:2d} | "
            f"pred={prediction_xy[landmark_id].tolist()} | "
            f"gt={ground_truth[landmark_id].tolist()} | "
            f"abs_err={error.tolist()}"
        )

    print("\nMetrics (image-space X/Y only):")
    print(f"2D MNAE:                    {metrics['2d_mnae_percent']:.4f}%")
    print(f"XY MAE:                     {metrics['xy_mae_pixels']:.6f} px")
    print(f"X MAE:                      {metrics['x_mae_pixels']:.6f} px")
    print(f"Y MAE:                      {metrics['y_mae_pixels']:.6f} px")

    print(
        "2D mean landmark distance: "
        f"{metrics['xy_mean_landmark_distance_pixels']:.6f} px"
    )

    print(
        f"Palm size:                  {metrics['palm_size_pixels']:.6f} px"
    )

    print("======================================================\n")

    plot_overlay(
        image,
        prediction_xy,
        ground_truth,
        index,
        args.plot_output
    )


if __name__ == "__main__":
    main()
