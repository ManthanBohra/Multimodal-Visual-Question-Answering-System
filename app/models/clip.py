from transformers import CLIPProcessor, CLIPModel
import torch
from PIL import Image
from app.utils.logger import log

class ClipModel:
    def __init__(self, device="cpu"):
        self.device = device
        self.processor = None
        self.model = None
        self.model_id = "openai/clip-vit-base-patch32"

    def load(self):
        log.info(f"Loading CLIP model: {self.model_id} on {self.device}")
        try:
            self.processor = CLIPProcessor.from_pretrained(self.model_id)
            self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
            log.info("CLIP model loaded successfully")
        except Exception as e:
            log.error(f"Failed to load CLIP model: {e}")
            raise e

    def answer_question(self, image: Image.Image, question: str) -> str:
        """
        CLIP isn't a generative VQA model by default, it computes similarity.
        For VQA, we might treat this as a zero-shot classification or just return a description.
        Here we implement a simple image-text similarity check or dummy VQA for demonstration,
        or we could use it to rank potential answers if we had a set of answers.
        
        For this system, let's assume we want to use it to validate if the question is relevant to the image
        or just return a placeholder saying CLIP is better for matching.
        
        However, to fit the VQA interface, we'll implement a 'classification' style VQA 
        where we check against Yes/No or simple categories if provided, 
        BUT standard VQA usually expects generation.
        
        Let's implement a 'captioning' fallback or similar if we strictly need to return text.
        Actually, let's just return a message saying CLIP is strictly for embedding/matching in this context,
        unless we implement a specific zero-shot classification workflow.
        """
        if not self.model or not self.processor:
            raise RuntimeError("Model not loaded")

        # Basic usage: calculate similarity between image and question
        inputs = self.processor(text=[question], images=image, return_tensors="pt", padding=True).to(self.device)
        outputs = self.model(**inputs)
        logits_per_image = outputs.logits_per_image  # this is the image-text similarity score
        probs = logits_per_image.softmax(dim=1) 
        
        score = probs.item()
        
        return f"CLIP Similarity Score for question: {score:.4f} (Note: CLIP is discriminative, not generative)"
