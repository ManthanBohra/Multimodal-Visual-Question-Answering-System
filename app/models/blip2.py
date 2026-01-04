from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch
from PIL import Image
from app.utils.logger import log

class Blip2Model:
    def __init__(self, device="cpu"):
        self.device = device
        self.processor = None
        self.model = None
        self.model_id = "Salesforce/blip2-opt-2.7b" # Smaller variant for easier loading

    def load(self):
        log.info(f"Loading BLIP-2 model: {self.model_id} on {self.device}")
        try:
            self.processor = Blip2Processor.from_pretrained(self.model_id)
            # Load with float16 if on cuda to save memory, otherwise float32
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                self.model_id, 
                torch_dtype=torch_dtype
            )
            self.model.to(self.device)
            log.info("BLIP-2 model loaded successfully")
        except Exception as e:
            log.error(f"Failed to load BLIP-2 model: {e}")
            raise e

    def answer_question(self, image: Image.Image, question: str) -> str:
        if not self.model or not self.processor:
            raise RuntimeError("Model not loaded")
        
        inputs = self.processor(images=image, text=question, return_tensors="pt").to(self.device, self.model.dtype)
        
        generated_ids = self.model.generate(**inputs, max_new_tokens=50)
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        
        return generated_text
