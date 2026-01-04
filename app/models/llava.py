from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
import torch
from PIL import Image
from app.utils.logger import log

class LlavaModel:
    def __init__(self, device="cpu"):
        self.device = device
        self.processor = None
        self.model = None
        self.model_id = "llava-hf/llava-v1.6-mistral-7b-hf" # Example ID

    def load(self):
        log.info(f"Loading LLaVA model: {self.model_id} on {self.device}")
        try:
            # LLaVA loading can be complex and heavy. 
            # We assume the user has appropriate environment.
            self.processor = LlavaNextProcessor.from_pretrained(self.model_id)
            
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = LlavaNextForConditionalGeneration.from_pretrained(
                self.model_id, 
                torch_dtype=torch_dtype, 
                low_cpu_mem_usage=True
            )
            self.model.to(self.device)
            log.info("LLaVA model loaded successfully")
        except Exception as e:
            log.error(f"Failed to load LLaVA model: {e}")
            raise e

    def answer_question(self, image: Image.Image, question: str) -> str:
        if not self.model or not self.processor:
            raise RuntimeError("Model not loaded")

        # LLaVA prompt template usually requires specific formatting
        prompt = f"[INST] <image>\n{question} [/INST]"
        
        inputs = self.processor(prompt, image, return_tensors="pt").to(self.device)
        
        output = self.model.generate(**inputs, max_new_tokens=100)
        generated_text = self.processor.decode(output[0], skip_special_tokens=True)
        
        # Post-processing to remove prompt
        if "[/INST]" in generated_text:
            generated_text = generated_text.split("[/INST]")[-1].strip()
            
        return generated_text
