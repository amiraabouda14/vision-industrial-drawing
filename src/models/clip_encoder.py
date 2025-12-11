"""CLIP-based vision encoder for extracting visual embeddings from drawings."""

import torch
import torch.nn as nn
from transformers import CLIPProcessor, CLIPModel


class CLIPEncoder(nn.Module):
    """
    CLIP Vision Encoder for extracting semantic visual features.
    
    Uses OpenAI's CLIP model to encode engineering drawings into
    high-dimensional visual embeddings aligned with text space.
    """
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        """
        Initialize CLIP encoder.
        
        Args:
            model_name: HuggingFace model identifier for CLIP variant
        """
        super().__init__()
        self.model_name = model_name
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.vision_dim = self.model.vision_model.config.hidden_size
        
    def forward(self, images):
        """
        Extract visual embeddings from images.
        
        Args:
            images: Tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Visual embeddings of shape (batch_size, vision_dim)
        """
        outputs = self.model.vision_model(images)
        image_features = outputs.pooler_output
        
        # Normalize embeddings
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features
    
    def encode_image(self, image_tensor):
        """Encode a single or batch of images."""
        return self.forward(image_tensor)
    
    def get_vision_dim(self):
        """Get output dimension of vision embeddings."""
        return self.vision_dim
