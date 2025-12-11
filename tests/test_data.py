"""Tests for data loading and preprocessing."""

import pytest
import torch
from src.data.preprocessing import preprocess_image


class TestPreprocessing:
    """Test suite for data preprocessing."""
    
    def test_preprocess_image_shape(self, tmp_path):
        """Test image preprocessing output shape."""
        # Create a dummy image
        from PIL import Image
        img = Image.new('RGB', (512, 512), color='red')
        img_path = tmp_path / "test.png"
        img.save(img_path)
        
        result = preprocess_image(str(img_path), size=(224, 224))
        
        assert result.shape == (3, 224, 224)
        assert result.dtype == torch.float32
    
    def test_preprocess_image_normalization(self, tmp_path):
        """Test that normalization is applied correctly."""
        from PIL import Image
        img = Image.new('RGB', (224, 224), color='white')
        img_path = tmp_path / "test.png"
        img.save(img_path)
        
        result = preprocess_image(str(img_path), normalize=True)
        
        # Check values are normalized to approximately [-2, 2] range
        assert result.max() <= 2.5
        assert result.min() >= -2.5
