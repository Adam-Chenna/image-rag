from supabase_client import supabase
from embedding import get_image_embedding, get_text_embedding
import uuid

BUCKET = "images"

def upload_image(file, name, description=""):
    """Upload image to Storage + store embedding in DB."""

    # 1. Upload file to Supabase Storage
    file_ext = file.name.split(".")[-1]
    storage_path = f"{uuid.uuid4()}.{file_ext}"

    file.seek(0)  # reset pointer after base64 read
    supabase.storage.from_(BUCKET).upload(
        storage_path,
        file.read(),
        {"content-type": f"image/{file_ext}"}
    )

    # 2. Get public URL
    public_url = supabase.storage.from_(BUCKET).get_public_url(storage_path)

    # 3. Get embedding (reopen since we read it)
    file.seek(0)
    embedding = get_image_embedding(file)

    # 4. Store in database
    supabase.table("images").insert({
        "name": name,
        "description": description,
        "storage_path": storage_path,
        "public_url": public_url,
        "embedding": embedding
    }).execute()

    return public_url


def search_by_image(file, top_k=5):
    """Find similar images using image query."""
    file.seek(0)
    embedding = get_image_embedding(file)
    return _vector_search(embedding, top_k)


def search_by_text(query, top_k=5):
    """Find similar images using text query (e.g. 'blue butterfly')."""
    embedding = get_text_embedding(query)
    return _vector_search(embedding, top_k)


def _vector_search(embedding, top_k):
    """Run pgvector cosine similarity search."""
    result = supabase.rpc("search_images", {
        "query_embedding": embedding,
        "match_count": top_k
    }).execute()
    return result.data