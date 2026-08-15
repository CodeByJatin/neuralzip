# NeuralZip — AI-Powered Image Compression Engine

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Architecture-Convolutional_Autoencoder-blueviolet.svg" alt="Autoencoder">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
</p>

## Overview

**NeuralZip** is a Deep Learning-based image compression engine that replaces traditional mathematical algorithms (JPEG, PNG, ZIP) with a trained **Convolutional Autoencoder**. Instead of scanning for repeating byte patterns, NeuralZip teaches a neural network to understand the *visual meaning* of an image, compress it into a tiny mathematical fingerprint (Latent Space), and reconstruct the full image on demand.

Images are stored in a custom binary file format called **`.nzip`** (Neural Zip) — a format invented from scratch for this project.

---

## How It Works

```text
[Input Image]
      |
      v
  ENCODER (Conv2d + ResBlocks)
      |  Shrinks (3, H, W) -> (16, H/8, W/8)
      v
  LATENT SPACE (The Compressed Fingerprint)
      |  Quantized float32 -> uint8, then zlib compressed
      v
  .nzip BINARY FILE (Custom Format: Header + Payload)
      |
      v
  DECODER (ConvTranspose2d + ResBlocks)
      |  Expands (16, H/8, W/8) -> (3, H, W)
      v
[Reconstructed Image]
```

### The Three Phases

1. **Training:** The Autoencoder learns to compress and reconstruct 64x64 image patches from the Kodak Benchmark Dataset using a combined **MSE + L1 + SSIM** loss function.
2. **Compression:** The trained Encoder converts any image into a tiny quantized latent tensor, packaged into a `.nzip` binary file.
3. **Decompression:** The Decoder reads the `.nzip` file and reconstructs the full RGB image.

---

## Results

| Metric | Value |
| :--- | :--- |
| Original Image | 736 KB (`kodim01.png`) |
| Compressed File | **40 KB** (`kodim01.nzip`) |
| Compression Ratio | **18x** |
| Model Weights | ~56 KB |
| Training Time (CPU) | ~5 minutes |

---

## Project Structure

```text
neuralzip/
├── dataset/kodak/          # 24 Kodak benchmark PNG images
├── dataset_loader.py       # PyTorch Dataset: loads images, extracts 64x64 patches
├── model.py                # ConvAutoencoder V2: Encoder + ResBlocks + Decoder
├── format_spec.py          # Custom .nzip binary file format specification
├── train.py                # Training loop: MSE + L1 + SSIM combined loss
├── compress.py             # CLI: python compress.py image.png image.nzip
├── decompress.py           # CLI: python decompress.py image.nzip restored.png
├── download_kodak.py       # Utility to download the Kodak dataset
└── weights.pth             # Trained model weights (generated after training)
```

---

## Installation & Usage

### 1. Clone & Install

```bash
git clone https://github.com/CodeByJatin/neuralzip.git
cd neuralzip
pip install torch torchvision numpy Pillow
```

### 2. Download the Kodak Dataset

```bash
python download_kodak.py
```

### 3. Train the Model

```bash
python train.py
```

### 4. Compress an Image

```bash
python compress.py my_photo.png my_photo.nzip
```

### 5. Decompress Back to PNG

```bash
python decompress.py my_photo.nzip my_photo_restored.png
```

---

## Key Technical Concepts

| Concept | Role in NeuralZip |
| :--- | :--- |
| **Convolutional Neural Network** | Filters that detect edges, textures, and visual patterns in images |
| **Autoencoder** | Self-supervised network that learns to compress and reconstruct its own input |
| **Residual Blocks (ResNet)** | Skip connections that preserve fine textures through the compression bottleneck |
| **Latent Space** | The tiny compressed fingerprint — the mathematical core of the `.nzip` file |
| **Quantization** | Converts 32-bit floats to 8-bit integers for compact binary storage |
| **SSIM Loss** | Perceptual loss that optimizes for human visual quality, not just pixel math |
| **Custom Binary Format** | The `.nzip` spec: magic bytes, metadata header, and zlib-compressed AI payload |

---

## Current Limitations

1. **CPU-Only Training:** The current implementation trains on CPU. Training on large datasets (COCO, DIV2K) is slow without GPU acceleration.
2. **Lossy Compression:** Like JPEG, the reconstructed image is not pixel-perfect. Fine details and sharp text may appear slightly smoothed.
3. **Fixed Patch Size:** The model trains on 64x64 patches. Very large images are processed as a whole, which may produce slightly different quality than patch-level training.
4. **No Bitrate Control:** The compression ratio is fixed by the architecture (bottleneck size). Users cannot dynamically choose between "high quality / large file" and "low quality / tiny file".
5. **Small Training Dataset:** Currently trained on only 24 Kodak images. Production models require 10,000+ diverse images for generalization.

---

## Future Upgrades & Goals

### Short-Term Improvements
- **GPU Training Support (CUDA):** Detect and use GPU automatically for 50-100x faster training.
- **Variable Bitrate Control:** Add a `--quality` flag to the CLI (e.g., `python compress.py photo.png photo.nzip --quality 85`) that adjusts the bottleneck size dynamically.
- **PSNR / SSIM Benchmarking Script:** A dedicated `benchmark.py` that compares NeuralZip output against JPEG and WebP at equivalent file sizes.
- **Larger Dataset Training:** Train on DIV2K (1,000 images) and COCO (330,000 images) for production-grade generalization.

### Medium-Term Architecture Upgrades
- **Variational Autoencoder (VAE):** Replace the standard Autoencoder with a VAE for sharper, more detailed reconstructions using learned probability distributions.
- **Entropy Coding (rANS / Arithmetic Coding):** Replace zlib with neural-optimized entropy coding for an additional 30-50% compression boost.
- **Perceptual Loss (LPIPS / VGG):** Add a pretrained VGG-based perceptual loss for even more visually accurate reconstructions.
- **ONNX / TFLite Export:** Export the trained model to ONNX or TensorFlow Lite for ultra-fast inference on edge devices and mobile phones.

### Long-Term Vision
- **Neural Video Compression:** Extend the architecture to compress video frames by exploiting temporal redundancy across sequential frames.
- **Domain-Specific Models:** Train specialized compressors for medical imaging (X-rays), satellite imagery, or security camera footage — achieving 100x+ compression in narrow domains.
- **Browser-Based Decompression:** Export the Decoder to WebAssembly (WASM) so `.nzip` files can be decompressed and viewed directly in a web browser.
- **Hybrid Codec Integration:** Combine NeuralZip with traditional codecs (AV1, H.265) for a hybrid pipeline where the neural network handles perceptual enhancement on top of standard compression.

---

*Built by [CodeByJatin](https://github.com/CodeByJatin)*
