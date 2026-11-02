import torch
from transformers import CLIPModel, CLIPProcessor


def load_plip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("vinid/plip").to(device).eval()
    processor = CLIPProcessor.from_pretrained("vinid/plip")
    return model, processor


@torch.no_grad()
def embed_images(model, processor, images):
    """Return L2-normalized PLIP image vectors (float32, shape [len(images), 512])."""
    inputs = processor(images=images, return_tensors="pt").to(model.device)
    feats = model.get_image_features(**inputs)
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats.cpu().numpy().astype("float32")