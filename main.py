"""
problem tanimi: stil transferi

veri seti: content ve style
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_image(image_path, max_size=400, shape=None):
    """
    image_path: yuklenecek gorselin dosya yolu
    max_size: gorselin maksimum pikseli, uzun goruntuleri hiz kazanmak icin 400 px e kadar kucultuyoruz
    shape: stil resmiyle ayni boyuta esitlemek icin (H, W) tuple
    """

    image = Image.open(image_path).convert("RGB")

    # boyutlandirma
    if shape is not None:
        size = shape  # stil ve icerik ayni H x W
    else:
        size = max(image.size)  # uzun kenari al
        if size > max_size:  # fazla uzun ise kirp
            size = max_size

    # donusumler
    in_transform = transforms.Compose([
        transforms.Resize((size, size) if isinstance(size, int) else size),  # yeniden boyutlandirma
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # her kanal icin ortalama
            std=[0.229, 0.224, 0.225]   # her kanal icin standart sapma
        )
    ])

    image = in_transform(image)[:3, :, :].unsqueeze(0)  # (3, H, W) -> (1, 3, H, W)
    return image.to(device)


# gorseli ekranda duzgun gosterme
def im_convert(tensor):
    """
    Tensoru tekrardan 0-1 araligina ve (H, W, 3) formuna getirir cunku matplotlib ile gorsellestirme yapicaz
    """
    image = tensor.clone().detach().cpu().squeeze(0)
    # std ile carp ve ortalama ile topla yani ters normalizasyon yap
    image = image * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    image = image.clamp(0, 1)  # degerleri 0-1 arasina sikistirma
    return image.permute(1, 2, 0).numpy()  # (3, H, W) -> (H, W, 3)