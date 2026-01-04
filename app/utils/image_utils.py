import base64
from io import BytesIO
from PIL import Image
import requests
from typing import Union

def load_image(image_source: Union[str, bytes, Image.Image]) -> Image.Image:
    """
    Load an image from various sources (path, url, bytes, or PIL Image).
    """
    if isinstance(image_source, Image.Image):
        return image_source
    
    if isinstance(image_source, str):
        if image_source.startswith("http"):
            response = requests.get(image_source, stream=True)
            response.raise_for_status()
            return Image.open(response.raw).convert("RGB")
        else:
            return Image.open(image_source).convert("RGB")
            
    if isinstance(image_source, bytes):
        return Image.open(BytesIO(image_source)).convert("RGB")
        
    raise ValueError("Unsupported image source type")

def image_to_base64(image: Image.Image) -> str:
    """
    Convert a PIL Image to a base64 string.
    """
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def base64_to_image(base64_str: str) -> Image.Image:
    """
    Convert a base64 string to a PIL Image.
    """
    image_data = base64.b64decode(base64_str)
    return Image.open(BytesIO(image_data)).convert("RGB")
