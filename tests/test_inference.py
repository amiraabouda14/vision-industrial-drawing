"""Tests for inference pipeline."""

import pytest
import torch
from src.inference.generator import SummaryGenerator
from src.inference.evaluator import ModelEvaluator


class TestSummaryGenerator:
    """Test suite for SummaryGenerator."""
    
    @pytest.fixture
    def generator(self):
        """Initialize generator for testing."""
        return SummaryGenerator()
    
    def test_generator_initialization(self, generator):
        """Test generator initialization."""
        assert generator.model is not None
        assert generator.device is not None
    
    def test_generate_summary(self, generator):
        """Test summary generation."""
        image = torch.randn(1, 3, 224, 224)
        summary = generator.generate(image)
        
        assert isinstance(summary, str)


class TestModelEvaluator:
    """Test suite for ModelEvaluator."""
    
    @pytest.fixture
    def evaluator(self):
        """Initialize evaluator for testing."""
        return ModelEvaluator()
    
    def test_evaluator_initialization(self, evaluator):
        """Test evaluator initialization."""
        assert evaluator is not None
    
    def test_evaluate(self, evaluator):
        """Test evaluation metrics computation."""
        predictions = ["test summary one", "test summary two"]
        references = ["reference one", "reference two"]
        
        results = evaluator.evaluate(predictions, references)
        
        assert 'bleu' in results
        assert 'rouge' in results
        assert 'meteor' in results
