from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    APP_NAME: str = "Multimodal VQA System"
    API_VERSION: str = "v1"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    DEFAULT_MODEL: str = "blip2"
    DEVICE: str = "cpu"

    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()
