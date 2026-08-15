import sys
import os
import torch
from PIL import Image
from torchvision import transforms
from model import ConvAutoencoder
import format_spec
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python compress.py <input_image.png> <output_file.nzip>")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    weights_path = 'weights.pth'
    
    if not os.path.exists(weights_path):
        print(f"Error: {weights_path} not found. Train the model first.")
        sys.exit(1)
        
    try:
        img = Image.open(input_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image {input_path}: {e}")
        sys.exit(1)
        
    # Resize to nearest multiple of 8
    width, height = img.size
    new_width = (width // 8) * 8
    new_height = (height // 8) * 8
    if new_width != width or new_height != height:
        print(f"Resizing image from {width}x{height} to {new_width}x{new_height}")
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    else:
        new_width = width
        new_height = height
        
    transform = transforms.ToTensor()
    img_tensor = transform(img).unsqueeze(0)
    
    model = ConvAutoencoder()
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    model.eval()
    
    with torch.no_grad():
        latent_tensor = model.compress(img_tensor)
        
    # Quantize to uint8 [0, 255]
    latent_numpy = latent_tensor.squeeze(0).numpy()
    latent_uint8 = (latent_numpy * 255.0).clip(0, 255).astype(np.uint8)
    
    channels, latent_h, latent_w = latent_uint8.shape
    latent_bytes = latent_uint8.tobytes()
    
    # Pack into .nzip format
    nzip_data = format_spec.pack_nzip(latent_bytes, new_width, new_height, channels)
    
    with open(output_path, 'wb') as f:
        f.write(nzip_data)
        
    orig_size = os.path.getsize(input_path)
    comp_size = len(nzip_data)
    
    print(f"Original size: {orig_size} bytes")
    print(f"Compressed size: {comp_size} bytes")
    print(f"Compression ratio: {orig_size / comp_size:.2f}x")

if __name__ == '__main__':
    main()
