import numpy as np
import torch

from PIL import Image


def extract_embedding(
    crop,
    dino_model,
    dino_transform,
    device="cpu"
):
    """
    Extract a normalized 768-dimensional DINOv2 embedding.

    Input:
        crop: PIL Image or OpenCV BGR NumPy image.

    Returns:
        Normalized float32 NumPy vector of shape (768,).
    """

    if crop is None:
        raise ValueError("Animal crop is empty.")

    # Convert input into RGB PIL image.
    if isinstance(crop, np.ndarray):

        if crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError("Expected a 3-channel image.")

        # OpenCV images are BGR.
        crop = Image.fromarray(crop[:, :, ::-1].astype(np.uint8))

    elif not isinstance(crop, Image.Image):
        raise TypeError("Crop must be a NumPy array or PIL Image.")

    crop = crop.convert("RGB")

    # Apply the same preprocessing used during training/testing.
    tensor = dino_transform(crop).unsqueeze(0).to(device)

    dino_model.eval()

    with torch.inference_mode():
        embedding = dino_model(tensor)

    embedding = embedding.reshape(-1).float()

    if embedding.numel() != 768:
        raise ValueError(
            f"Expected 768-dimensional embedding, "
            f"received {embedding.numel()}."
        )

    embedding = embedding.cpu().numpy().astype(np.float32)

    norm = np.linalg.norm(embedding)

    if not np.isfinite(embedding).all() or norm == 0:
        raise ValueError("Invalid DINOv2 embedding.")

    return embedding / norm
