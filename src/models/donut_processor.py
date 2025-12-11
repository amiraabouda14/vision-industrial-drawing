"""Donut-based document processor for layout understanding and text extraction."""

import torch
import torch.nn as nn
from transformers import DonutProcessor, VisionEncoderDecoderModel


class DonutProcessor(nn.Module):
    """
    Donut Document Understanding Transformer.
    
    Processes engineering drawings for layout analysis and text extraction.
    Donut is an OCR-free document understanding transformer that jointly
    models visual and textual information.
    """
    
    def __init__(self, model_name: str = "naver-clova-ix/donut-base"):
        """
        Initialize Donut processor.
        
        Args:
            model_name: HuggingFace model identifier for Donut variant
        """
        super().__init__()
        self.model_name = model_name
        self.processor = DonutProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
        
    def forward(self, images):
        """
        Process images for document understanding.
        
        Args:
            images: Tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Dictionary with predictions and intermediate features
        """
        # Extract image features
        pixel_values = self.processor(images, return_tensors="pt").pixel_values
        outputs = self.model.encoder(pixel_values)
        
        return {
            "encoder_outputs": outputs,
            "pixel_values": pixel_values
        }
    
    def extract_layout(self, image):
        """Extract document layout structure."""
        outputs = self.forward(image)
        return outputs
    
    def extract_text(self, image):
        """Extract text from document image."""
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        task_prompt = "<s_cord-v2>"
        decoder_input_ids = self.processor.tokenizer(
            task_prompt, 
            add_special_tokens=False, 
            return_tensors="pt"
        ).input_ids
        
        outputs = self.model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=1024,
            early_stopping=True,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1,
            bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
        )
        
        return outputs
