"""Image and text preprocessing utilities."""

from PIL import Image
import torch
import torchvision.transforms as transforms
from typing import Union, Tuple


def preprocess_image(
    image: Union[str, Image.Image],
    size: Tuple[int, int] = (224, 224),
    normalize: bool = True
) -> torch.Tensor:
    """
    Preprocess an image for model input.
    
    Args:
        image: Path to image file or PIL Image object
        size: Target image size
        normalize: Whether to normalize with ImageNet statistics
        
    Returns:
        Preprocessed image tensor
    """
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])
    
    if normalize:
        transform = transforms.Compose([
            transform,
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transform(image)


def batch_preprocess_images(
    image_paths: list,
    size: Tuple[int, int] = (224, 224)
) -> torch.Tensor:
    """
    Preprocess a batch of images.
    
    Args:
        image_paths: List of paths to image files
        size: Target image size
        
    Returns:
        Batch of preprocessed images
    """
    images = [preprocess_image(path, size) for path in image_paths]
    return torch.stack(images)
