import sys
import os
import torch
from torchvision.transforms.functional import to_pil_image
from model import ConvAutoencoder
import format_spec
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python decompress.py <input_file.nzip> <output_image.png>")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    weights_path = 'weights.pth'
    
    if not os.path.exists(weights_path):
        print(f"Error: {weights_path} not found. Train the model first.")
        sys.exit(1)
        
    try:
        with open(input_path, 'rb') as f:
            nzip_data = f.read()
    except Exception as e:
        print(f"Error reading file {input_path}: {e}")
        sys.exit(1)
        
    try:
        latent_bytes, width, height, channels = format_spec.unpack_nzip(nzip_data)
    except Exception as e:
        print(f"Failed to unpack NZIP file: {e}")
        sys.exit(1)
        
    latent_h = height // 8
    latent_w = width // 8
    
    expected_size = channels * latent_h * latent_w
    if len(latent_bytes) != expected_size:
        print(f"Error: Unpacked data size {len(latent_bytes)} does not match expected {expected_size}")
        sys.exit(1)
        
    latent_numpy = np.frombuffer(latent_bytes, dtype=np.uint8).reshape(channels, latent_h, latent_w)
    
    # Dequantize uint8 back to float [0,1]
    latent_float = latent_numpy.astype(np.float32) / 255.0
    latent_tensor = torch.from_numpy(latent_float).unsqueeze(0)
    
    model = ConvAutoencoder()
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    model.eval()
    
    with torch.no_grad():
        reconstructed = model.decompress(latent_tensor)
        
    reconstructed_tensor = reconstructed.squeeze(0).clamp(0, 1)
    img = to_pil_image(reconstructed_tensor)
    
    img.save(output_path)
    
    comp_size = len(nzip_data)
    decomp_size = os.path.getsize(output_path)
    
    print(f"Decompressed file saved to {output_path}")
    print(f"Image size: {width}x{height}")
    print(f"Compressed size: {comp_size} bytes")
    print(f"Output image size: {decomp_size} bytes")

if __name__ == '__main__':
    main()
