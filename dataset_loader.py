import os
import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class KodakDataset(Dataset):
    def __init__(self, data_dir, samples_per_epoch=2000, crop_size=64):
        self.samples_per_epoch = samples_per_epoch
        self.images = []
        image_paths = glob.glob(os.path.join(data_dir, '*.png'))
        for path in image_paths:
            try:
                img = Image.open(path).convert('RGB')
                self.images.append(img)
            except Exception as e:
                print(f"Error loading {path}: {e}")
        
        if not self.images:
            print("Warning: No images found in the dataset directory.")
            
        self.transform = transforms.Compose([
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor()
        ])

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        if not self.images:
            raise RuntimeError("No images available in the dataset.")
        import random
        img = random.choice(self.images)
        return self.transform(img)

def get_dataloader(data_dir, batch_size=16, samples_per_epoch=2000, num_workers=0):
    dataset = KodakDataset(data_dir, samples_per_epoch=samples_per_epoch)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

if __name__ == '__main__':
    dl = get_dataloader(os.path.join('dataset', 'kodak'))
    print("Dataset loader ready. Test batch:")
    for batch in dl:
        print(f"Batch shape: {batch.shape}")
        break
