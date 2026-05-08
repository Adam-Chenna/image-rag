import requests
import base64
import os
from PIL import Image
import io

JINA_API_KEY = os.getenv("JINA_API_KEY")

def image_to_base64(image_input):
    """Convert PIL image or file path to base64 string."""
    if isinstance(image_input, str):
        with open(image_input, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    elif hasattr(image_input, "read"):  # file-like (Streamlit UploadedFile)
        return base64.b64encode(image_input.read()).decode("utf-8")
    return None

def get_image_embedding(image_input):
    """Send base64 image to Jina and get back a vector."""
    b64 = image_to_base64(image_input)

    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "jina-clip-v2",     # it supports both images and text
            "input": [{"image": b64}]
        }
    )

    result = response.json()
    return result["data"][0]["embedding"]   # returns list of 1024 floats

def get_text_embedding(text):
    """Get embedding for a text query (for Q&A search)."""
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "jina-clip-v2",
            "input": [{"text": text}]
        }
    )

    result = response.json()
    return result["data"][0]["embedding"]