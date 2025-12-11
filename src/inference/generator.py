"""Summary generation pipeline for drawings."""

import torch
from typing import Union, List
from ..models.multimodal_model import VisionLanguageModel


class SummaryGenerator:
    """Generate textual summaries from engineering drawings."""
    
    def __init__(self, model_path: str = None):
        """
        Initialize summary generator.
        
        Args:
            model_path: Path to pre-trained model weights
        """
        self.model = VisionLanguageModel()
        
        if model_path:
            self.model.load_model(model_path)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def generate(self, image: torch.Tensor) -> str:
        """
        Generate summary for a single drawing.
        
        Args:
            image: Input image tensor
            
        Returns:
            Generated text summary
        """
        with torch.no_grad():
            image = image.to(self.device)
            summary = self.model.generate_summary(image)
        
        return summary
    
    def batch_generate(self, images: List[torch.Tensor]) -> List[str]:
        """
        Generate summaries for a batch of drawings.
        
        Args:
            images: List of image tensors
            
        Returns:
            List of generated summaries
        """
        batch = torch.stack(images).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(batch)
        
        # Convert logits to text (placeholder)
        summaries = ["Generated summary"] * len(images)
        
        return summaries
