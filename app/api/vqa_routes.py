from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from typing import Optional
from pydantic import BaseModel
from app.services.vqa_service import vqa_service
from app.utils.logger import log

router = APIRouter()

class VQARequest(BaseModel):
    question: str
    image_url: Optional[str] = None
    model_name: Optional[str] = "blip2"

class VQAResponse(BaseModel):
    answer: str
    confidence_score: float
    reasoning: str
    execution_time: float
    model_used: str

@router.post("/predict", response_model=VQAResponse)
async def predict_vqa(
    question: str = Form(...),
    model_name: str = Form("blip2"),
    file: Optional[UploadFile] = File(None),
    image_url: Optional[str] = Form(None)
):
    """
    Endpoint for Visual Question Answering.
    Accepts an image file OR an image URL, along with a question.
    """
    if not file and not image_url:
        raise HTTPException(status_code=400, detail="Either image file or image URL must be provided")

    try:
        image_source = None
        if file:
            image_source = await file.read()
        else:
            image_source = image_url

        result = await vqa_service.process_query(image_source, question, model_name)
        return result

    except Exception as e:
        log.error(f"API Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
def health_check():
    return {"status": "healthy"}
