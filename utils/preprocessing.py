"""
utils/preprocessing.py
Helper functions for image loading, preprocessing, and post-processing.
"""
import numpy as np
from PIL import Image

IMAGE_SIZE = 256
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]


def load_and_preprocess(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL Image to a normalised NumPy batch ready for model inference.

    Args:
        image: PIL Image (any mode)

    Returns:
        np.ndarray of shape (1, IMAGE_SIZE, IMAGE_SIZE, 3), float32, values in [0, 255]
        (the model's first layer handles rescaling internally)
    """
    img = image.convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def decode_prediction(predictions: np.ndarray):
    """
    Decode raw softmax predictions.

    Args:
        predictions: np.ndarray of shape (1, num_classes) or (num_classes,)

    Returns:
        tuple: (class_name: str, confidence_percent: float, all_probs: list[float])
    """
    preds = predictions[0] if predictions.ndim == 2 else predictions
    idx = int(np.argmax(preds))
    conf = float(np.max(preds)) * 100
    all_probs = [float(p) for p in preds]
    return CLASS_NAMES[idx], conf, all_probs


def is_valid_image(file_bytes: bytes, min_size: int = 50) -> tuple:
    """
    Basic validation that the uploaded bytes represent a valid, minimum-size image.

    Returns:
        (is_valid: bool, error_message: str)
    """
    try:
        img = Image.open(__import__("io").BytesIO(file_bytes))
        img.verify()
        img = Image.open(__import__("io").BytesIO(file_bytes))
        w, h = img.size
        if w < min_size or h < min_size:
            return False, f"Image too small ({w}×{h}). Minimum is {min_size}×{min_size} px."
        return True, ""
    except Exception as e:
        return False, f"Invalid image file: {e}"
