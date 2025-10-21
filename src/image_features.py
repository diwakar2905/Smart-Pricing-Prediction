# Optional: extract image embeddings using torchvision (ResNet50)
# This module gracefully falls back if torch is not installed.

import os
import numpy as np


def def extract_resnet50_embeddings(image_paths, batch_size=32, device='cpu'):
    try:
        import torch
        import torchvision.models as models
        import torchvision.transforms as transforms
        from PIL import Image
    except Exception as e:
        raise ImportError("torch and torchvision required for image embedding extraction") from e

    model = models.resnet50(pretrained=True)
    # remove final fc
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model.eval()
    model.to(device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    embeddings = []
    n = len(image_paths)
    idx = 0
    while idx < n:
        batch_paths = image_paths[idx: idx + batch_size]
        imgs = []
        valid_indices = []
        for i,p in enumerate(batch_paths):
            try:
                img = Image.open(p).convert('RGB')
                img = transform(img)
                imgs.append(img)
                valid_indices.append(i)
            except Exception:
                # append a zero tensor for missing/invalid images
                imgs.append(torch.zeros(3,224,224))
        batch_tensor = torch.stack(imgs).to(device)
        with torch.no_grad():
            out = model(batch_tensor)
            out = out.view(out.size(0), -1).cpu().numpy()
        embeddings.append(out)
        idx += batch_size
    embeddings = np.vstack(embeddings)
    return embeddings