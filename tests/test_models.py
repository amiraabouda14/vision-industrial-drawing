"""Tests for model components."""

import pytest
import torch
from src.models.multimodal_model import VisionLanguageModel


class TestVisionLanguageModel:
    """Test suite for VisionLanguageModel."""
    
    @pytest.fixture
    def model(self):
        """Initialize model for testing."""
        return VisionLanguageModel()
    
    @pytest.fixture
    def sample_input(self):
        """Create sample input tensor."""
        return torch.randn(2, 3, 224, 224)
    
    def test_model_forward(self, model, sample_input):
        """Test forward pass."""
        outputs = model(sample_input)
        
        assert 'clip_features' in outputs
        assert 'donut_features' in outputs
        assert 'fused_features' in outputs
        assert 'summary_logits' in outputs
    
    def test_model_output_shapes(self, model, sample_input):
        """Test output tensor shapes."""
        outputs = model(sample_input)
        
        assert outputs['summary_logits'].shape[0] == 2  # batch size
        assert len(outputs['clip_features'].shape) == 2
        assert len(outputs['donut_features'].shape) == 2
    
    def test_model_save_load(self, model, tmp_path):
        """Test model saving and loading."""
        save_path = tmp_path / "test_model.pt"
        
        model.save_model(str(save_path))
        assert save_path.exists()
        
        model.load_model(str(save_path))
