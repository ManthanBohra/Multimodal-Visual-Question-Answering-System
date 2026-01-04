from app.models.blip2 import Blip2Model
from app.models.llava import LlavaModel
from app.models.clip import ClipModel
from app.core.config import get_settings
from app.utils.logger import log

settings = get_settings()

class ModelLoader:
    _instance = None
    _models = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def get_model(self, model_name: str = None):
        if not model_name:
            model_name = settings.DEFAULT_MODEL
        
        if model_name in self._models:
            return self._models[model_name]
        
        log.info(f"Initializing model: {model_name}")
        
        if model_name == "blip2":
            model = Blip2Model(device=settings.DEVICE)
        elif model_name == "llava":
            model = LlavaModel(device=settings.DEVICE)
        elif model_name == "clip":
            model = ClipModel(device=settings.DEVICE)
        else:
            raise ValueError(f"Unknown model: {model_name}")
            
        # Lazy loading logic - load only when requested if not already loaded
        # Or we could load at startup. Let's load now.
        try:
            model.load()
            self._models[model_name] = model
            return model
        except Exception as e:
            log.error(f"Error loading model {model_name}: {e}")
            raise e

model_loader = ModelLoader()
