import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

import torch.ao.quantization as quant
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

from model import Generator, generate_hadamard_zigzag_patterns
from losses import compute_psnr, SSIM


def parse_args():
    parser = argparse.ArgumentParser(description="INT8 PTQ + visualization for SPI Generator")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .pth/.pth.gz checkpoint")
    parser.add_argument("--output_dir", type=str, default="int8_compare_output", help="Output directory")

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--measurement_file", type=str, default=None,
                             help="Path to measurements .npy, shape (m,) or (B,m)")
    input_group.add_argument("--image_path", type=str, default=None,
                             help="Path to one image; script will simulate measurements")
    input_group.add_argument("--image_dir", type=str, default=None,
                             help="Path to image directory; process first N images")

    parser.add_argument("--patterns_path", type=str, default=None,
                        help="Path to pattern.npy/patterns.npy for image->measurement simulation")
    parser.add_argument("--use_checkpoint_patterns", action="store_true",
                        help="Try pattern.npy/patterns.npy in checkpoint directory")

    parser.add_argument("--backend", type=str, default="fbgemm", choices=["fbgemm", "qnnpack"],
                        help="Quantization backend")
    parser.add_argument("--num_calib", type=int, default=64, help="Calibration samples")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of images to process/visualize when using --image_dir")
    parser.add_argument("--img_size", type=int, default=None,
                        help="Override image size when checkpoint has no metadata")
    parser.add_argument("--base_features", type=int, default=None,
                        help="Override base features when checkpoint has no metadata")
    parser.add_argument("--n_measurements", type=int, default=None,
                        help="Override n_measurements when checkpoint has no metadata")

    return parser.parse_args()


def resolve_patterns_path(model_path: str, patterns_path: str | None, prefer_checkpoint_patterns: bool) -> str | None:
    if patterns_path:
        return patterns_path
    model_dir = os.path.dirname(model_path) or "."
    if prefer_checkpoint_patterns:
        candidates = [os.path.join(model_dir, "pattern.npy"), os.path.join(model_dir, "patterns.npy")]
    else:
        candidates = [os.path.join(model_dir, "patterns.npy"), os.path.join(model_dir, "pattern.npy")]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def load_checkpoint(model_path: str, map_location="cpu"):
    if model_path.endswith(".pth.gz"):
        import gzip
        import pickle
        with gzip.open(model_path, "rb") as f:
            ckpt = pickle.load(f)
        return ckpt
    return torch.load(model_path, map_location=map_location)


def extract_model_config(ckpt, args):
    n_measurements = args.n_measurements
    img_size = args.img_size
    base_features = args.base_features

    if isinstance(ckpt, dict) and "model_config" in ckpt:
        cfg = ckpt["model_config"]
        n_measurements = n_measurements or cfg.get("n_measurements")
        img_size = img_size or cfg.get("img_size")
        base_features = base_features or cfg.get("base_features")

    if isinstance(ckpt, dict):
        saved_args = ckpt.get("args", {})
        n_measurements = n_measurements or saved_args.get("n_measurements")
        img_size = img_size or saved_args.get("img_size")
        base_features = base_features or saved_args.get("base_features")

    # Conservative defaults if metadata missing
    n_measurements = n_measurements or 1024
    img_size = img_size or 128
    base_features = base_features or 64
    return int(n_measurements), int(img_size), int(base_features)


def normalize_state_dict(ckpt):
    if isinstance(ckpt, dict) and "generator_state_dict" in ckpt:
        sd = ckpt["generator_state_dict"]
    elif isinstance(ckpt, dict):
        sd = ckpt
    else:
        raise ValueError("Unsupported checkpoint format")

    # Full SPIModel -> generator-only
    if any(k.startswith("generator.") for k in sd.keys()):
        out = {}
        for k, v in sd.items():
            if k.startswith("generator."):
                out[k[len("generator."):]] = v
        return out

    out = {}
    for k, v in sd.items():
        if not k.startswith("encoder.") and not k.startswith("discriminator."):
            out[k] = v
    return out


def load_generator(model_path: str, args):
    ckpt = load_checkpoint(model_path, map_location="cpu")
    n_measurements, img_size, base_features = extract_model_config(ckpt, args)
    n_pixels = img_size * img_size

    sd = normalize_state_dict(ckpt)

    # Fallback: infer measurements from old linear weights
    if args.n_measurements is None and "initial_mapping.0.weight" in sd:
        n_measurements = int(sd["initial_mapping.0.weight"].shape[1])

    gen = Generator(
        n_measurements=n_measurements,
        n_pixels=n_pixels,
        img_size=img_size,
        base_features=base_features,
    ).cpu().eval()

    load_result = gen.load_state_dict(sd, strict=False)
    print(f"Loaded generator from: {model_path}")
    print(f"  n_measurements={n_measurements}, img_size={img_size}, base_features={base_features}")
    print(f"  missing_keys={len(load_result.missing_keys)}, unexpected_keys={len(load_result.unexpected_keys)}")

    return gen, n_measurements, img_size


def load_measurements_from_file(path: str, n_measurements: int) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] != n_measurements:
        raise ValueError(f"measurement length mismatch: expected {n_measurements}, got {arr.shape[1]}")
    return arr.astype(np.float32)


def load_image_tensor(image_path: str, img_size: int) -> torch.Tensor:
    img = Image.open(image_path).convert("L").resize((img_size, img_size))
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def list_image_files(image_dir: str):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = []
    for f in sorted(os.listdir(image_dir)):
        if Path(f).suffix.lower() in exts:
            files.append(os.path.join(image_dir, f))
    return files


def build_measurements_from_image(image_t: torch.Tensor, model_path: str, args, n_measurements: int, img_size: int):
    patterns_path = resolve_patterns_path(model_path, args.patterns_path, args.use_checkpoint_patterns)
    if patterns_path and os.path.exists(patterns_path):
        patterns = np.load(patterns_path).astype(np.float32)
        print(f"Loaded patterns for simulation: {patterns_path}")
    else:
        patterns = generate_hadamard_zigzag_patterns(img_size, n_measurements).astype(np.float32)
        print("No patterns file found; using generated Hadamard patterns for simulation")

    expected_shape = (n_measurements, img_size * img_size)
    if patterns.shape != expected_shape:
        raise ValueError(f"pattern shape mismatch: expected {expected_shape}, got {patterns.shape}")

    x_flat = image_t.view(1, -1)
    pat = torch.from_numpy(patterns)
    y = F.linear(x_flat, pat)
    return y.numpy().astype(np.float32)


def build_calib_tensor(meas_np: np.ndarray, num_calib: int) -> torch.Tensor:
    if meas_np.shape[0] >= num_calib:
        calib = meas_np[:num_calib]
    else:
        reps = int(np.ceil(num_calib / meas_np.shape[0]))
        calib = np.tile(meas_np, (reps, 1))[:num_calib]
        # small jitter to avoid degenerate calibration stats
        calib = calib + np.random.normal(0, 1e-3, calib.shape).astype(np.float32)
    return torch.from_numpy(calib).float()


def quantize_fx_int8(model_fp32: torch.nn.Module, calib: torch.Tensor, backend: str):
    torch.backends.quantized.engine = backend
    qconfig_mapping = quant.get_default_qconfig_mapping(backend)
    example_inputs = (calib[:1],)

    prepared = prepare_fx(model_fp32, qconfig_mapping, example_inputs=example_inputs)
    with torch.no_grad():
        for i in range(calib.shape[0]):
            _ = prepared(calib[i:i + 1])
    model_int8 = convert_fx(prepared)
    model_int8.eval()
    return model_int8


def tensor_to_img(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0, 0]
    return np.clip(arr, 0.0, 1.0)


def save_image(arr01: np.ndarray, path: str):
    Image.fromarray((arr01 * 255).astype(np.uint8)).save(path)


def psnr_ssim_pair(pred_01: np.ndarray, gt_01: np.ndarray, ssim_fn: SSIM):
    pred_t = torch.from_numpy(pred_01).float().unsqueeze(0).unsqueeze(0)
    gt_t = torch.from_numpy(gt_01).float().unsqueeze(0).unsqueeze(0)
    psnr = compute_psnr(pred_t, gt_t)
    ssim = ssim_fn(pred_t, gt_t).item()
    return psnr, ssim


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model_fp32, n_measurements, img_size = load_generator(args.model_path, args)

    gt_img = None
    gt_batch = None
    if args.measurement_file:
        measurements_np = load_measurements_from_file(args.measurement_file, n_measurements)
    elif args.image_path:
        image_t = load_image_tensor(args.image_path, img_size)
        gt_img = image_t
        measurements_np = build_measurements_from_image(image_t, args.model_path, args, n_measurements, img_size)
    else:
        image_files = list_image_files(args.image_dir)
        if not image_files:
            raise FileNotFoundError(f"No images found in directory: {args.image_dir}")
        image_files = image_files[:args.num_samples]
        print(f"Found {len(image_files)} images in {args.image_dir}, processing first {len(image_files)}")

        gt_list = []
        meas_list = []
        for p in image_files:
            image_t = load_image_tensor(p, img_size)
            gt_list.append(image_t)
            meas = build_measurements_from_image(image_t, args.model_path, args, n_measurements, img_size)
            meas_list.append(meas)
        gt_batch = torch.cat(gt_list, dim=0)  # (B,1,H,W)
        measurements_np = np.concatenate(meas_list, axis=0).astype(np.float32)

    calib = build_calib_tensor(measurements_np, args.num_calib)
    test_input = torch.from_numpy(measurements_np).float()

    print("Quantizing to INT8 (FX PTQ)...")
    model_int8 = quantize_fx_int8(model_fp32, calib, args.backend)

    with torch.no_grad():
        out_fp32 = model_fp32(test_input)
        out_int8 = model_int8(test_input)

    # Single-sample artifacts (first sample) for compatibility
    fp32_img = tensor_to_img(out_fp32[0:1])
    int8_img = tensor_to_img(out_int8[0:1])
    diff_img = np.abs(fp32_img - int8_img)

    fp32_path = os.path.join(args.output_dir, "recon_fp32.png")
    int8_path = os.path.join(args.output_dir, "recon_int8.png")
    diff_path = os.path.join(args.output_dir, "recon_abs_diff.png")
    save_image(fp32_img, fp32_path)
    save_image(int8_img, int8_path)
    save_image(np.clip(diff_img / (diff_img.max() + 1e-8), 0, 1), diff_path)

    psnr_fp32_int8 = compute_psnr(
        out_int8.float(),
        out_fp32.float()
    )
    ssim_fn = SSIM()
    ssim_fp32_int8 = ssim_fn(out_int8.float(), out_fp32.float()).item()

    psnr_gt_fp32 = None
    ssim_gt_fp32 = None
    psnr_gt_int8 = None
    ssim_gt_int8 = None
    if gt_img is not None:
        gt = gt_img.float()
        psnr_gt_fp32 = compute_psnr(out_fp32[:1], gt)
        ssim_gt_fp32 = ssim_fn(out_fp32[:1], gt).item()
        psnr_gt_int8 = compute_psnr(out_int8[:1], gt)
        ssim_gt_int8 = ssim_fn(out_int8[:1], gt).item()
    elif gt_batch is not None:
        gt = gt_batch.float()
        psnr_gt_fp32 = compute_psnr(out_fp32, gt)
        ssim_gt_fp32 = ssim_fn(out_fp32, gt).item()
        psnr_gt_int8 = compute_psnr(out_int8, gt)
        ssim_gt_int8 = ssim_fn(out_int8, gt).item()

    # Save quantized model
    int8_model_path = os.path.join(args.output_dir, "generator_int8_fx.pth")
    torch.save(model_int8.state_dict(), int8_model_path)
    orig_size_mb = os.path.getsize(args.model_path) / (1024 * 1024)
    int8_size_mb = os.path.getsize(int8_model_path) / (1024 * 1024)
    compression_ratio = (orig_size_mb / int8_size_mb) if int8_size_mb > 0 else float("inf")

    # Visualization panel
    if gt_img is not None:
        gt_np = tensor_to_img(gt_img)
        fp32_psnr, fp32_ssim = psnr_ssim_pair(fp32_img, gt_np, ssim_fn)
        int8_psnr, int8_ssim = psnr_ssim_pair(int8_img, gt_np, ssim_fn)
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Ground Truth")
        axes[0].axis("off")
        axes[1].imshow(fp32_img, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(f"FP32\nPSNR={fp32_psnr:.2f}, SSIM={fp32_ssim:.4f}")
        axes[1].axis("off")
        axes[2].imshow(int8_img, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title(f"INT8\nPSNR={int8_psnr:.2f}, SSIM={int8_ssim:.4f}")
        axes[2].axis("off")
        axes[3].imshow(diff_img, cmap="magma")
        axes[3].set_title(f"|FP32-INT8|\nPSNR={psnr_fp32_int8:.2f}, SSIM={ssim_fp32_int8:.4f}")
        axes[3].axis("off")
    elif gt_batch is not None:
        n_show = min(args.num_samples, out_fp32.shape[0], 10)
        fig, axes = plt.subplots(3, n_show, figsize=(3 * n_show, 9))
        if n_show == 1:
            axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
        for i in range(n_show):
            gt_np = tensor_to_img(gt_batch[i:i+1])
            fp_np = tensor_to_img(out_fp32[i:i+1])
            q_np = tensor_to_img(out_int8[i:i+1])
            fp_psnr, fp_ssim = psnr_ssim_pair(fp_np, gt_np, ssim_fn)
            q_psnr, q_ssim = psnr_ssim_pair(q_np, gt_np, ssim_fn)
            axes[0, i].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
            axes[0, i].set_title("GT")
            axes[0, i].axis("off")
            axes[1, i].imshow(fp_np, cmap="gray", vmin=0, vmax=1)
            axes[1, i].set_title(f"FP32\nP:{fp_psnr:.2f} S:{fp_ssim:.3f}")
            axes[1, i].axis("off")
            axes[2, i].imshow(q_np, cmap="gray", vmin=0, vmax=1)
            axes[2, i].set_title(f"INT8\nP:{q_psnr:.2f} S:{q_ssim:.3f}")
            axes[2, i].axis("off")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(fp32_img, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("FP32")
        axes[0].axis("off")
        axes[1].imshow(int8_img, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("INT8")
        axes[1].axis("off")
        axes[2].imshow(diff_img, cmap="magma")
        axes[2].set_title(f"|FP32-INT8|\nPSNR={psnr_fp32_int8:.2f}, SSIM={ssim_fp32_int8:.4f}")
        axes[2].axis("off")

    plt.tight_layout()
    panel_path = os.path.join(args.output_dir, "quant_compare.png")
    plt.savefig(panel_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Report
    report_path = os.path.join(args.output_dir, "quant_report.txt")
    with open(report_path, "w") as f:
        f.write("INT8 PTQ Compare Report\n")
        f.write("=" * 50 + "\n")
        f.write(f"Model: {args.model_path}\n")
        f.write(f"Backend: {args.backend}\n")
        f.write(f"Model size before quantization: {orig_size_mb:.2f} MB\n")
        f.write(f"Model size after quantization:  {int8_size_mb:.2f} MB\n")
        f.write(f"Compression ratio (before/after): {compression_ratio:.2f}x\n")
        f.write(f"n_measurements: {n_measurements}\n")
        f.write(f"img_size: {img_size}\n")
        f.write(f"Calibration samples: {calib.shape[0]}\n")
        f.write(f"FP32 vs INT8: PSNR={psnr_fp32_int8:.4f}, SSIM={ssim_fp32_int8:.6f}\n")
        if gt_img is not None:
            f.write(f"GT vs FP32: PSNR={psnr_gt_fp32:.4f}, SSIM={ssim_gt_fp32:.6f}\n")
            f.write(f"GT vs INT8: PSNR={psnr_gt_int8:.4f}, SSIM={ssim_gt_int8:.6f}\n")
        if gt_batch is not None:
            f.write(f"GT(batch) vs FP32: PSNR={psnr_gt_fp32:.4f}, SSIM={ssim_gt_fp32:.6f}\n")
            f.write(f"GT(batch) vs INT8: PSNR={psnr_gt_int8:.4f}, SSIM={ssim_gt_int8:.6f}\n")
        f.write(f"INT8 state_dict: {int8_model_path}\n")
        f.write(f"Panel: {panel_path}\n")

    print("Done.")
    print(f"Saved INT8 model: {int8_model_path}")
    print(f"Model size before: {orig_size_mb:.2f} MB")
    print(f"Model size after:  {int8_size_mb:.2f} MB")
    print(f"Compression ratio: {compression_ratio:.2f}x")
    print(f"Saved panel: {panel_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
