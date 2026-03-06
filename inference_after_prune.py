"""
Inference script for Pruned SPI Generator

This script loads a pruned and exported generator model for inference.
Designed for deployment scenarios where:
1. Patterns are pre-loaded on DMD
2. Measurements come from hardware or simulation
3. Fast reconstruction is needed

Usage:
    # From measurement file
    python inference_for_deploy.py --model_path deploy_pruned_output/generator_pruned_full.pth \
                                   --measurement_file measurements.npy \
                                   --output_dir inference_output

    # From image (simulated measurement)
    python inference_for_deploy.py --model_path deploy_pruned_output/generator_pruned_full.pth \
                                   --image_path test_image.png \
                                   --output_dir inference_output

    # Batch inference from directory
    python inference_for_deploy.py --model_path deploy_pruned_output/generator_pruned_full.pth \
                                   --image_dir test_images/ \
                                   --output_dir inference_output
"""

import os
import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

from model import Generator
from utils import Mish
from losses import compute_psnr, SSIM


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Inference with Pruned SPI Generator')
    
    # Model
    parser.add_argument('--model_path', default='assets/spi_pruned.pth.gz',type=str,
                        help='Path to pruned model checkpoint')
    parser.add_argument('--before_model_path', type=str, default=None,
                        help='Optional path to pre-pruning model checkpoint for side-by-side comparison')
    parser.add_argument('--patterns_path', type=str, default=None,
                        help='Path to patterns file (.npy)')
    parser.add_argument('--use_checkpoint_patterns', action='store_true',
                        help='Prefer pattern.npy / patterns.npy from model/checkpoint directory')
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--measurement_file', default=None, type=str,
                            help='Path to 1D measurement data (.npy)')
    input_group.add_argument('--image_path', type=str,
                            help='Path to input image or image directory (will simulate measurement)')
    input_group.add_argument('--image_dir', type=str,
                            help='Directory of images for batch processing')
    
    # Output
    parser.add_argument('--output_dir', type=str, default='inference_output',
                        help='Directory to save outputs')
    parser.add_argument('--save_numpy', action='store_true',
                        help='Also save reconstruction as numpy array')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of samples to visualize in a stitched comparison figure')
    
    # Inference options
    parser.add_argument('--noise_std', type=float, default=0.05,
                        help='Add noise to simulated measurements')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for batch inference')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run inference speed benchmark')
    parser.add_argument('--num_benchmark_runs', type=int, default=100,
                        help='Number of runs for benchmark')
    
    # Device
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Device to use')
    
    return parser.parse_args()


class PrunedGeneratorInference:
    """
    Inference class for pruned SPI Generator.
    
    Optimized for deployment with minimal dependencies.
    """
    
    def __init__(
        self,
        model_path,
        patterns_path=None,
        use_checkpoint_patterns=False,
        load_patterns=True,
        device='auto'
    ):
        """
        Initialize inference engine.
        
        Args:
            model_path: Path to pruned model checkpoint
            patterns_path: Path to patterns file (optional)
            device: 'auto', 'cuda', or 'cpu'
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Inference device: {self.device}")
        
        # Load model
        self._load_model(model_path)
        
        self.patterns = None
        if load_patterns:
            self._load_patterns(model_path, patterns_path, use_checkpoint_patterns)
        
        print(f"PrunedGeneratorInference initialized:")
        print(f"  Image size: {self.img_size}x{self.img_size}")
        print(f"  Measurements: {self.n_measurements}")
    
    def _load_model(self, model_path):
        """Load the pruned generator model (supports .pth, .pth.gz formats)."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Handle compressed format
        if model_path.endswith('.pth.gz'):
            import gzip
            import pickle
            print(f"Loading compressed model from: {model_path}")
            with gzip.open(model_path, 'rb') as f:
                checkpoint = pickle.load(f)
            # Compressed format is just state_dict in FP16
            state_dict = {k: v.float() for k, v in checkpoint.items()}
            # Use default config for compressed models
            self.n_measurements = 2048
            self.img_size = 128
            self.n_pixels = self.img_size * self.img_size
            self.base_features = 64
        else:
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Get model config
            if 'model_config' in checkpoint:
                config = checkpoint['model_config']
                self.n_measurements = config['n_measurements']
                self.n_pixels = config['n_pixels']
                self.img_size = config['img_size']
                self.base_features = config['base_features']
            else:
                # Fall back to training args if available
                saved_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
                self.n_measurements = saved_args.get('n_measurements', None)
                self.img_size = saved_args.get('img_size', 128)
                self.base_features = saved_args.get('base_features', 64)
                self.n_pixels = self.img_size * self.img_size
            
            # Load weights
            if 'generator_state_dict' in checkpoint:
                state_dict = checkpoint['generator_state_dict']
            else:
                state_dict = checkpoint

            # Infer n_measurements from weights when config/args are missing.
            if self.n_measurements is None:
                if 'initial_mapping.0.weight' in state_dict:
                    # Old generator with Linear
                    self.n_measurements = int(state_dict['initial_mapping.0.weight'].shape[1])
                elif 'initial_mapping.weight' in state_dict:
                    self.n_measurements = int(state_dict['initial_mapping.weight'].shape[1])
                else:
                    # Final fallback (legacy default)
                    self.n_measurements = 1024
        
        # Create generator
        self.generator = Generator(
            n_measurements=self.n_measurements,
            n_pixels=self.n_pixels,
            img_size=self.img_size,
            base_features=self.base_features
        ).to(self.device)

        # Normalize checkpoint keys to generator-only format.
        # Handles:
        # 1) pure generator keys: "unet.inc..."
        # 2) full SPIModel keys: "generator.unet.inc..." / "encoder...."
        normalized_state_dict = {}
        has_generator_prefix = any(k.startswith('generator.') for k in state_dict.keys())
        if has_generator_prefix:
            for key, value in state_dict.items():
                if key.startswith('generator.'):
                    normalized_state_dict[key[len('generator.'):]] = value
        else:
            # Keep keys that can belong to generator directly
            for key, value in state_dict.items():
                if not key.startswith('encoder.') and not key.startswith('discriminator.'):
                    normalized_state_dict[key] = value

        load_result = self.generator.load_state_dict(normalized_state_dict, strict=False)
        self.generator.eval()
        
        # Count parameters
        total_params = sum(p.numel() for p in self.generator.parameters())
        nonzero_params = sum((p != 0).sum().item() for p in self.generator.parameters())
        sparsity = 1 - nonzero_params / total_params
        
        print(f"Loaded model from: {model_path}")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Non-zero parameters: {nonzero_params:,}")
        print(f"  Sparsity: {sparsity:.2%}")
        print(f"  Loaded generator params: {len(normalized_state_dict)} tensors")
        print(f"  Missing keys: {len(load_result.missing_keys)}")
        print(f"  Unexpected keys: {len(load_result.unexpected_keys)}")
        
        # Store prune info if available
        self.prune_info = checkpoint.get('prune_info', {}) if isinstance(checkpoint, dict) else {}
    
    def _resolve_patterns_path(self, model_path, patterns_path, use_checkpoint_patterns):
        """Resolve path to sampling matrix file."""
        if patterns_path:
            return patterns_path

        model_dir = os.path.dirname(model_path) or '.'
        candidates = []
        if use_checkpoint_patterns:
            candidates.extend([
                os.path.join(model_dir, 'pattern.npy'),
                os.path.join(model_dir, 'patterns.npy'),
            ])
        else:
            candidates.extend([
                os.path.join(model_dir, 'patterns.npy'),
                os.path.join(model_dir, 'pattern.npy'),
            ])

        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load_patterns(self, model_path, patterns_path, use_checkpoint_patterns=False):
        """Load measurement patterns."""
        resolved_path = self._resolve_patterns_path(
            model_path, patterns_path, use_checkpoint_patterns
        )

        if resolved_path is not None:
            patterns_path = resolved_path
            patterns = np.load(patterns_path)
            expected_shape = (self.n_measurements, self.n_pixels)
            if patterns.shape != expected_shape:
                raise ValueError(
                    f"Pattern shape mismatch. Expected {expected_shape}, got {patterns.shape} "
                    f"from {patterns_path}"
                )
            self.patterns = torch.from_numpy(patterns).float().to(self.device)
            print(f"Loaded patterns from: {patterns_path}")
            print(f"  Shape: {self.patterns.shape}")
        else:
            # Generate default Hadamard patterns
            from model import generate_hadamard_zigzag_patterns
            patterns = generate_hadamard_zigzag_patterns(self.img_size, self.n_measurements)
            self.patterns = torch.from_numpy(patterns).float().to(self.device)
            print(f"Generated default Hadamard patterns")
            print(f"  Shape: {self.patterns.shape}")
    
    def simulate_measurement(self, image, noise_std=0.0):
        """
        Simulate measurement from image.
        
        Args:
            image: Tensor of shape (B, 1, H, W) or (1, H, W) or (H, W)
            noise_std: Standard deviation of measurement noise
        
        Returns:
            Measurements tensor of shape (B, m)
        """
        if self.patterns is None:
            raise RuntimeError("Patterns are not loaded. Please provide --patterns_path or enable pattern loading.")

        # Handle different input shapes
        if image.dim() == 2:
            image = image.unsqueeze(0).unsqueeze(0)
        elif image.dim() == 3:
            image = image.unsqueeze(0)
        
        batch_size = image.shape[0]
        image = image.to(self.device)
        
        # Flatten and compute measurements
        x_flat = image.view(batch_size, -1)
        measurements = F.linear(x_flat, self.patterns)
        
        # Add noise
        if noise_std > 0:
            noise = torch.randn_like(measurements) * noise_std
            measurements = measurements + noise
        
        return measurements
    
    @torch.no_grad()
    def reconstruct(self, measurements):
        """
        Reconstruct image from measurements.
        
        Args:
            measurements: Tensor of shape (B, m) or (m,)
        
        Returns:
            Reconstructed image tensor of shape (B, 1, H, W)
        """
        if measurements.dim() == 1:
            measurements = measurements.unsqueeze(0)

        if measurements.shape[1] != self.n_measurements:
            raise ValueError(
                f"Measurement length mismatch. Model expects {self.n_measurements}, "
                f"got {measurements.shape[1]}"
            )
        
        measurements = measurements.to(self.device)
        reconstructed = self.generator(measurements)
        
        return reconstructed
    
    @torch.no_grad()
    def reconstruct_from_numpy(self, measurements_np):
        """
        Reconstruct from numpy measurements.
        
        Args:
            measurements_np: Numpy array of shape (m,) or (B, m)
        
        Returns:
            Reconstructed image as numpy array (H, W) or (B, H, W)
        """
        measurements = torch.from_numpy(measurements_np).float()
        reconstructed = self.reconstruct(measurements)
        
        result = reconstructed.cpu().numpy()
        if result.shape[0] == 1:
            return result[0, 0]  # (H, W)
        else:
            return result[:, 0]  # (B, H, W)
    
    @torch.no_grad()
    def reconstruct_from_image(self, image, noise_std=0.0):
        """
        Full pipeline: image -> measurement -> reconstruction.
        
        Args:
            image: Tensor or numpy array (H, W) or (B, 1, H, W)
            noise_std: Measurement noise
        
        Returns:
            Reconstructed image tensor
        """
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        
        measurements = self.simulate_measurement(image, noise_std)
        reconstructed = self.reconstruct(measurements)
        
        return reconstructed, measurements
    
    def benchmark(self, batch_size=1, num_runs=100, warmup=10):
        """
        Benchmark inference speed.
        
        Args:
            batch_size: Batch size for benchmark
            num_runs: Number of inference runs
            warmup: Number of warmup runs
        
        Returns:
            Dictionary with timing statistics
        """
        print(f"\nBenchmarking inference speed...")
        print(f"  Batch size: {batch_size}")
        print(f"  Num runs: {num_runs}")
        
        # Create dummy input
        dummy_measurements = torch.randn(batch_size, self.n_measurements).to(self.device)
        
        # Warmup
        for _ in range(warmup):
            _ = self.reconstruct(dummy_measurements)
        
        # Synchronize if using CUDA
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        
        # Benchmark
        times = []
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = self.reconstruct(dummy_measurements)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append(end - start)
        
        times = np.array(times) * 1000  # Convert to ms
        
        results = {
            'batch_size': batch_size,
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'median_ms': np.median(times),
            'throughput_fps': batch_size * 1000 / np.mean(times),
        }
        
        print(f"\nBenchmark Results:")
        print(f"  Mean: {results['mean_ms']:.2f} ms")
        print(f"  Std: {results['std_ms']:.2f} ms")
        print(f"  Min: {results['min_ms']:.2f} ms")
        print(f"  Max: {results['max_ms']:.2f} ms")
        print(f"  Throughput: {results['throughput_fps']:.1f} FPS")
        
        return results


def load_image(image_path, img_size):
    """Load and preprocess an image."""
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img)  # (1, H, W)
    
    return img_tensor


def process_single_image(
    inference_engine,
    image_path,
    output_dir,
    noise_std=0.0,
    save_numpy=False,
    before_inference_engine=None
):
    """Process a single image."""
    img_size = inference_engine.img_size
    
    # Load image
    image = load_image(image_path, img_size)
    image = image.unsqueeze(0)  # (1, 1, H, W)
    
    # Reconstruct (after pruning)
    reconstructed, measurements = inference_engine.reconstruct_from_image(image, noise_std)
    reconstructed_before = None
    if before_inference_engine is not None:
        if before_inference_engine.n_measurements == measurements.shape[1]:
            reconstructed_before = before_inference_engine.reconstruct(measurements)
        else:
            # Fallback: simulate measurements with before-model configuration.
            reconstructed_before, _ = before_inference_engine.reconstruct_from_image(image, noise_std)
    
    # Convert to numpy
    original_np = image.squeeze().numpy()
    reconstructed_np = reconstructed.squeeze().cpu().numpy()
    reconstructed_before_np = None
    if reconstructed_before is not None:
        reconstructed_before_np = reconstructed_before.squeeze().cpu().numpy()
    measurements_np = measurements.squeeze().cpu().numpy()
    
    # Compute metrics
    psnr = compute_psnr(reconstructed, image.to(inference_engine.device))
    ssim_fn = SSIM().to(inference_engine.device)
    ssim = ssim_fn(reconstructed, image.to(inference_engine.device)).item()
    psnr_before = None
    ssim_before = None
    if reconstructed_before is not None:
        psnr_before = compute_psnr(reconstructed_before, image.to(inference_engine.device))
        ssim_before = ssim_fn(reconstructed_before, image.to(inference_engine.device)).item()
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    base_name = Path(image_path).stem
    
    # Save reconstructed image
    recon_path = os.path.join(output_dir, f'{base_name}_reconstructed.png')
    recon_uint8 = (np.clip(reconstructed_np, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(recon_uint8).save(recon_path)
    if reconstructed_before_np is not None:
        recon_before_path = os.path.join(output_dir, f'{base_name}_before_prune.png')
        recon_before_uint8 = (np.clip(reconstructed_before_np, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(recon_before_uint8).save(recon_before_path)
    else:
        recon_before_path = None
    
    # Save numpy if requested
    if save_numpy:
        np.save(os.path.join(output_dir, f'{base_name}_reconstructed.npy'), reconstructed_np)
        np.save(os.path.join(output_dir, f'{base_name}_measurements.npy'), measurements_np)
    
    # Create visualization
    n_cols = 4 if reconstructed_before_np is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    
    axes[0].imshow(original_np, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    axes[1].plot(measurements_np)
    axes[1].set_title(f'Measurements (m={len(measurements_np)})')
    axes[1].set_xlabel('Index')
    axes[1].set_ylabel('Value')
    axes[1].grid(True, alpha=0.3)
    
    if reconstructed_before_np is not None:
        axes[2].imshow(reconstructed_before_np, cmap='gray', vmin=0, vmax=1)
        axes[2].set_title(f'Before Prune\nPSNR: {psnr_before:.2f} dB, SSIM: {ssim_before:.4f}')
        axes[2].axis('off')

        axes[3].imshow(reconstructed_np, cmap='gray', vmin=0, vmax=1)
        axes[3].set_title(f'After Prune\nPSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}')
        axes[3].axis('off')
    else:
        axes[2].imshow(reconstructed_np, cmap='gray', vmin=0, vmax=1)
        axes[2].set_title(f'Reconstructed\nPSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}')
        axes[2].axis('off')
    
    plt.tight_layout()
    viz_path = os.path.join(output_dir, f'{base_name}_comparison.png')
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Processed: {image_path}")
    if psnr_before is not None:
        print(f"  Before Prune - PSNR: {psnr_before:.2f} dB, SSIM: {ssim_before:.4f}")
        print(f"  After Prune  - PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")
    else:
        print(f"  PSNR: {psnr:.2f} dB")
        print(f"  SSIM: {ssim:.4f}")
    print(f"  Saved: {recon_path}")
    if recon_before_path is not None:
        print(f"  Saved: {recon_before_path}")
    
    return {
        'psnr': psnr,
        'ssim': ssim,
        'psnr_before': psnr_before,
        'ssim_before': ssim_before,
        'path': recon_path
    }


def process_measurement_file(
    inference_engine,
    measurement_file,
    output_dir,
    save_numpy=False,
    before_inference_engine=None
):
    """Process measurements from file."""
    # Load measurements
    measurements_np = np.load(measurement_file)
    print(f"Loaded measurements from: {measurement_file}")
    print(f"  Shape: {measurements_np.shape}")
    
    # Handle batch or single
    if measurements_np.ndim == 1:
        measurements_np = measurements_np[np.newaxis, :]
    
    # Reconstruct
    reconstructed_np = inference_engine.reconstruct_from_numpy(measurements_np)
    reconstructed_before_np = None
    if before_inference_engine is not None:
        if measurements_np.shape[1] != before_inference_engine.n_measurements:
            raise ValueError(
                "Measurement length mismatch for before-model comparison: "
                f"before model expects {before_inference_engine.n_measurements}, "
                f"measurement file provides {measurements_np.shape[1]}. "
                "Use an image input mode for auto-resimulation, or provide matching measurement files."
            )
        reconstructed_before_np = before_inference_engine.reconstruct_from_numpy(measurements_np)
    if reconstructed_np.ndim == 2:
        reconstructed_np = reconstructed_np[np.newaxis, :]
    if reconstructed_before_np is not None and reconstructed_before_np.ndim == 2:
        reconstructed_before_np = reconstructed_before_np[np.newaxis, :]
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    base_name = Path(measurement_file).stem
    
    for i in range(reconstructed_np.shape[0]):
        recon = reconstructed_np[i]
        recon_before = reconstructed_before_np[i] if reconstructed_before_np is not None else None
        
        # Save image
        recon_path = os.path.join(output_dir, f'{base_name}_{i:04d}_after_prune.png')
        recon_uint8 = (np.clip(recon, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(recon_uint8).save(recon_path)
        if recon_before is not None:
            recon_before_path = os.path.join(output_dir, f'{base_name}_{i:04d}_before_prune.png')
            recon_before_uint8 = (np.clip(recon_before, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(recon_before_uint8).save(recon_before_path)
        
        if save_numpy:
            np.save(os.path.join(output_dir, f'{base_name}_{i:04d}_reconstructed.npy'), recon)
        
        print(f"  Saved: {recon_path}")
    
    # Visualization for first few
    n_show = min(4, reconstructed_np.shape[0])
    if reconstructed_before_np is not None:
        fig, axes = plt.subplots(2, n_show, figsize=(4 * n_show, 8))
        if n_show == 1:
            axes = np.array([[axes[0]], [axes[1]]])
        for i in range(n_show):
            axes[0, i].imshow(reconstructed_before_np[i], cmap='gray', vmin=0, vmax=1)
            axes[0, i].set_title(f'Sample {i+1} Before')
            axes[0, i].axis('off')
            axes[1, i].imshow(reconstructed_np[i], cmap='gray', vmin=0, vmax=1)
            axes[1, i].set_title(f'Sample {i+1} After')
            axes[1, i].axis('off')
    else:
        fig, axes = plt.subplots(1, n_show, figsize=(4 * n_show, 4))
        if n_show == 1:
            axes = [axes]
        for i in range(n_show):
            axes[i].imshow(reconstructed_np[i], cmap='gray', vmin=0, vmax=1)
            axes[i].set_title(f'Sample {i+1}')
            axes[i].axis('off')
    
    plt.tight_layout()
    viz_path = os.path.join(output_dir, f'{base_name}_reconstructions.png')
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualization: {viz_path}")


def process_image_directory(inference_engine, image_dir, output_dir, noise_std=0.0, 
                           batch_size=1, save_numpy=False, num_samples=None,
                           before_inference_engine=None):
    """Process all images in a directory."""
    # Get image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    image_files = [
        f for f in os.listdir(image_dir)
        if Path(f).suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {image_dir}")
        return
    
    image_files = sorted(image_files)
    total_found = len(image_files)
    if num_samples is not None and num_samples > 0:
        image_files = image_files[:num_samples]
        print(f"Found {total_found} images in {image_dir}, processing first {len(image_files)}")
    else:
        print(f"Found {len(image_files)} images in {image_dir}")
    
    results = []
    comparison_samples = []
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        result = process_single_image(
            inference_engine, img_path, output_dir, 
            noise_std=noise_std, save_numpy=save_numpy,
            before_inference_engine=before_inference_engine
        )
        results.append(result)

        # Keep a small subset for stitched visualization
        if len(comparison_samples) < 1000:
            img_size = inference_engine.img_size
            image = load_image(img_path, img_size).unsqueeze(0).to(inference_engine.device)
            with torch.no_grad():
                reconstructed, measurements = inference_engine.reconstruct_from_image(image, noise_std)
                reconstructed_before = None
                if before_inference_engine is not None:
                    if before_inference_engine.n_measurements == measurements.shape[1]:
                        reconstructed_before = before_inference_engine.reconstruct(measurements)
                    else:
                        reconstructed_before, _ = before_inference_engine.reconstruct_from_image(image, noise_std)
            comparison_samples.append(
                (
                    image.squeeze().cpu().numpy(),
                    reconstructed_before.squeeze().cpu().numpy() if reconstructed_before is not None else None,
                    reconstructed.squeeze().cpu().numpy(),
                )
            )
    
    # Summary
    avg_psnr = np.mean([r['psnr'] for r in results])
    avg_ssim = np.mean([r['ssim'] for r in results])
    avg_psnr_before = None
    avg_ssim_before = None
    before_psnr_vals = [r['psnr_before'] for r in results if r['psnr_before'] is not None]
    before_ssim_vals = [r['ssim_before'] for r in results if r['ssim_before'] is not None]
    if before_psnr_vals:
        avg_psnr_before = np.mean(before_psnr_vals)
        avg_ssim_before = np.mean(before_ssim_vals)
    
    print(f"\n{'='*60}")
    print(f"Batch Processing Complete")
    print(f"{'='*60}")
    print(f"  Images processed: {len(results)}")
    if avg_psnr_before is not None:
        print(f"  Before Prune - Average PSNR: {avg_psnr_before:.2f} dB, SSIM: {avg_ssim_before:.4f}")
        print(f"  After Prune  - Average PSNR: {avg_psnr:.2f} dB, SSIM: {avg_ssim:.4f}")
    else:
        print(f"  Average PSNR: {avg_psnr:.2f} dB")
        print(f"  Average SSIM: {avg_ssim:.4f}")
    
    # Save summary
    summary_path = os.path.join(output_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Batch Inference Summary\n")
        f.write(f"{'='*50}\n\n")
        f.write(f"Images processed: {len(results)}\n")
        if avg_psnr_before is not None:
            f.write(f"Before Prune - Average PSNR: {avg_psnr_before:.2f} dB\n")
            f.write(f"Before Prune - Average SSIM: {avg_ssim_before:.4f}\n")
            f.write(f"After Prune  - Average PSNR: {avg_psnr:.2f} dB\n")
            f.write(f"After Prune  - Average SSIM: {avg_ssim:.4f}\n\n")
        else:
            f.write(f"Average PSNR: {avg_psnr:.2f} dB\n")
            f.write(f"Average SSIM: {avg_ssim:.4f}\n\n")
        f.write(f"Individual Results:\n")
        for r in results:
            if r['psnr_before'] is not None:
                f.write(
                    f"  {Path(r['path']).stem}: "
                    f"Before(PSNR={r['psnr_before']:.2f}, SSIM={r['ssim_before']:.4f}) | "
                    f"After(PSNR={r['psnr']:.2f}, SSIM={r['ssim']:.4f})\n"
                )
            else:
                f.write(f"  {Path(r['path']).stem}: PSNR={r['psnr']:.2f}, SSIM={r['ssim']:.4f}\n")
    
    print(f"  Summary saved: {summary_path}")

    # Stitched comparison figure:
    # if before model exists -> 3 rows: Original / Before / After
    # else -> 2 rows: Original / After
    n_samples = min(getattr(inference_engine, 'num_samples', 10), len(comparison_samples))
    if n_samples > 0:
        ssim_fn = SSIM()
        has_before = comparison_samples[0][1] is not None
        n_rows = 3 if has_before else 2
        fig, axes = plt.subplots(n_rows, n_samples, figsize=(3 * n_samples, 3 * n_rows))
        if n_samples == 1:
            if n_rows == 3:
                axes = np.array([[axes[0]], [axes[1]], [axes[2]]])
            else:
                axes = np.array([[axes[0]], [axes[1]]])

        for i in range(n_samples):
            original_np, recon_before_np, recon_np = comparison_samples[i]
            orig_t = torch.from_numpy(original_np).float().unsqueeze(0).unsqueeze(0)
            recon_t = torch.from_numpy(recon_np).float().unsqueeze(0).unsqueeze(0)
            psnr = compute_psnr(recon_t, orig_t)
            ssim = ssim_fn(recon_t, orig_t).item()
            if recon_before_np is not None:
                recon_before_t = torch.from_numpy(recon_before_np).float().unsqueeze(0).unsqueeze(0)
                psnr_before = compute_psnr(recon_before_t, orig_t)
                ssim_before = ssim_fn(recon_before_t, orig_t).item()

            axes[0, i].imshow(original_np, cmap='gray', vmin=0, vmax=1)
            axes[0, i].set_title('Original')
            axes[0, i].axis('off')

            if recon_before_np is not None:
                axes[1, i].imshow(recon_before_np, cmap='gray', vmin=0, vmax=1)
                axes[1, i].set_title(f'Before (PSNR: {psnr_before:.2f}, SSIM: {ssim_before:.3f})')
                axes[2, i].imshow(recon_np, cmap='gray', vmin=0, vmax=1)
                axes[2, i].set_title(f'After (PSNR: {psnr:.2f}, SSIM: {ssim:.3f})')
                axes[2, i].axis('off')
            else:
                axes[1, i].imshow(recon_np, cmap='gray', vmin=0, vmax=1)
                axes[1, i].set_title(f'Recon (PSNR: {psnr:.2f}, SSIM: {ssim:.3f})')
            axes[1, i].axis('off')

        plt.tight_layout()
        stitched_path = os.path.join(output_dir, 'reconstruction_results.png')
        plt.savefig(stitched_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Stitched comparison saved: {stitched_path}")


def main():
    args = parse_args()

    need_patterns = args.image_path is not None or args.image_dir is not None
    
    # Create inference engine
    inference = PrunedGeneratorInference(
        model_path=args.model_path,
        patterns_path=args.patterns_path,
        use_checkpoint_patterns=args.use_checkpoint_patterns,
        load_patterns=need_patterns,
        device=args.device
    )
    inference.num_samples = args.num_samples

    before_inference = None
    if args.before_model_path:
        before_inference = PrunedGeneratorInference(
            model_path=args.before_model_path,
            patterns_path=args.patterns_path,
            use_checkpoint_patterns=args.use_checkpoint_patterns,
            load_patterns=need_patterns,
            device=args.device
        )
        before_inference.num_samples = args.num_samples
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run benchmark if requested
    if args.benchmark:
        inference.benchmark(
            batch_size=args.batch_size,
            num_runs=args.num_benchmark_runs
        )
    
    # Process based on input type
    if args.measurement_file:
        process_measurement_file(
            inference, 
            args.measurement_file, 
            args.output_dir,
            save_numpy=args.save_numpy,
            before_inference_engine=before_inference
        )
    elif args.image_path:
        if os.path.isdir(args.image_path):
            process_image_directory(
                inference,
                args.image_path,
                args.output_dir,
                noise_std=args.noise_std,
                batch_size=args.batch_size,
                save_numpy=args.save_numpy,
                num_samples=args.num_samples,
                before_inference_engine=before_inference
            )
        else:
            process_single_image(
                inference,
                args.image_path,
                args.output_dir,
                noise_std=args.noise_std,
                save_numpy=args.save_numpy,
                before_inference_engine=before_inference
            )
    elif args.image_dir:
        process_image_directory(
            inference,
            args.image_dir,
            args.output_dir,
            noise_std=args.noise_std,
            batch_size=args.batch_size,
            save_numpy=args.save_numpy,
            num_samples=args.num_samples,
            before_inference_engine=before_inference
        )
    
    print(f"\nInference complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
