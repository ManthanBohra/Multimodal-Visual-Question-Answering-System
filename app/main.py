from fastapi import FastAPI
from app.api import vqa_routes
from app.core.config import get_settings
from app.utils.logger import log

settings = get_settings()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.API_VERSION,
    description="Production-ready Multimodal VQA System API"
)

app.include_router(vqa_routes.router, prefix="/api/v1", tags=["VQA"])

@app.on_event("startup")
async def startup_event():
    log.info("Starting up VQA System...")
    # Optional: Preload default model
    # from app.core.model_loader import model_loader
    # model_loader.get_model(settings.DEFAULT_MODEL)

@app.get("/")
def root():
    return {
        "message": f"Welcome to {settings.APP_NAME}",
        "docs": "/docs",
        "version": settings.API_VERSION
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
