import os
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "dataset", "kodak")
os.makedirs(SAVE_DIR, exist_ok=True)

# List of working mirror templates
MIRRORS = [
    "http://r0k.us/graphics/kodak/kodak/{filename}",
    "https://raw.githubusercontent.com/alexandre-hughes/Kodak/master/{filename}",
    "https://raw.githubusercontent.com/kalpeshjp/Kodak-dataset/master/{filename}",
]

# Set a standard User-Agent header
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

print(f"Downloading Kodak Dataset into: {SAVE_DIR}\n")

success_count = 0
for i in range(1, 25):
    filename = f"kodim{i:02d}.png"
    save_path = os.path.join(SAVE_DIR, filename)
    
    if os.path.exists(save_path) and os.path.getsize(save_path) > 1000:
        print(f"  [{i:02d}/24] {filename} already exists. Skipping.")
        success_count += 1
        continue
        
    downloaded = False
    for mirror in MIRRORS:
        url = mirror.format(filename=filename)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response, open(save_path, 'wb') as out_file:
                out_file.write(response.read())
            print(f"  [{i:02d}/24] Downloaded {filename}")
            success_count += 1
            downloaded = True
            break
        except Exception:
            continue
            
    if not downloaded:
        print(f"  [{i:02d}/24] Failed to download {filename} from all mirrors.")

print(f"\nCompleted! Successfully downloaded {success_count}/24 images into:\n{SAVE_DIR}")
