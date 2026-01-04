from app.core.model_loader import model_loader
from app.core.confidence import calculate_confidence, format_confidence_response
from app.utils.image_utils import load_image
from app.utils.logger import log
import time

class VQAService:
    def __init__(self):
        pass

    async def process_query(self, image_source, question: str, model_name: str = None):
        try:
            log.info(f"Processing VQA request for model: {model_name}")
            
            # 1. Load Image
            start_time = time.time()
            image = load_image(image_source)
            
            # 2. Get Model
            model = model_loader.get_model(model_name)
            
            # 3. Generate Answer
            answer = model.answer_question(image, question)
            
            # 4. Calculate Confidence (Mocked/Simplified)
            # In a real system, we would extract logits from the model output
            confidence_score = calculate_confidence(None) 
            
            # 5. Format Response
            result = format_confidence_response(answer, confidence_score)
            
            result["execution_time"] = round(time.time() - start_time, 4)
            result["model_used"] = model_name
            
            log.info(f"VQA Request completed: {result}")
            return result

        except Exception as e:
            log.error(f"Error processing VQA request: {str(e)}")
            raise e

vqa_service = VQAService()
