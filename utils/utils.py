from torch.utils.data import Dataset
import os
from PIL import Image
from torchvision import transforms 


class ImageFolderDataset(Dataset):
    def __init__(self, root, transform=None):
        super(ImageFolderDataset, self).__init__()

        self.root = root
        self.transform = transform

        # self.files = list(os.listdir(root))
        # self.files = [p for p in self.files if p.lower().endswith(('.jpg', '.png', '.jpeg'))]


        #Recursively find all images inside the folder and subfolders
        self.files=[]

        for root_dir, dirs, files in os.walk(root):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.files.append(os.path.join(root_dir, file))

        self.files.sort()
        print(f"Loaded {len(self.files)} images from {root}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        # Try another image if the current image is corrupted
        # or exceeds PIL's decompression limit.
        for attempt in range(len(self.files)):
            image_path = self.files[(idx + attempt)%len(self.files)]
            try:
                with Image.open(image_path) as img:
                    image = img.convert('RGB')

                if self.transform:
                    image = self.transform(image)

                return image 

            except(
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
                OSError,
                ValueError
            ) as e:
                print(f"Skipping problematic image: {image_path}")
                print(f"Reason: {e}")
        raise RuntimeError("No valid images found in the dataset.")    

def get_transform(size, crop, final_size):
    transform_list = []
    if size > 0:
        transform_list.append(transforms.Resize(size))
    if crop:
        transform_list.append(transforms.RandomCrop(final_size))
    else:
        transform_list.append(transforms.Resize(final_size))

    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)


def adaptive_instance_normalization(content_feat, style_feat):
    # [batch size, channels, h, w]
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized_content_feat = (content_feat - content_mean.expand(size))/content_std.expand(size)
    return normalized_content_feat * style_std.expand(size)+ style_mean.expand(size)


def calc_mean_std(feat, eps=1e-5):
    # [batch size, channels, h, w]
    size = feat.size()
    assert (len(size) == 4)
    batch_size, channels = size[:2]
    feat_mean = feat.view(batch_size, channels, -1).mean(dim=2).view(batch_size, channels, 1,1)
    feat_var = feat.view(batch_size, channels, -1).var(dim=2, unbiased=False) + eps
    feat_std = feat_var.sqrt().view(batch_size,channels,1,1)
    return feat_mean, feat_std


        

