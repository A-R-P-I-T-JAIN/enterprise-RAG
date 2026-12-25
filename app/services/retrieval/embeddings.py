import time
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings
import logfire

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768

_active_model = None
_model_type: str | None = None

def _probe_gemini():
    """Try one embed call to verify gemini is reachable"""
    try:
        model = GoogleGenerativeAIEmbeddings(
            model = "models/gemini-embedding-2-preview",
            google_api_key = settings.GEMINI_API_KEY,
        )
        model.embed_query("test")
        logfire.info("Gemini embeddings probe successful")
        return model
        
    except Exception as e:
        logfire.warning(f"Failed to probe Gemini embeddings: {e}")
        return False
    
def _load_fallback():
    """Load the fallback embedding model"""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-mpnet-base-v2")
    logfire.info("Fallback embeddings loaded")
    return model

def _init():
    global _active_model, _model_type
    
    if _active_model is not None:
        return
    
    gemini = _probe_gemini()
    if gemini:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"
        
def get_embedding_dim() -> int:
    """Get the dimension of the active embedding model"""
    _init()
    if _model_type == "gemini":
        return _GEMINI_DIM
    elif _model_type == "fallback":
        return _FALLBACK_DIM
    else:
        raise RuntimeError("No active embedding model found")
    

def _embed_batch(batch: list[str]) -> list[list[float]]:
    if _model_type == "gemini":
        for attemp in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ["rate limit", "quota exceeded", "429"])
                if is_rate_limit and attemp < 3:
                    logfire.warning(f"Rate limit hit on Gemini embeddings, retrying in {2 ** attemp} seconds...")
                    time.sleep(2 ** attemp)
                else:
                    logfire.error(f"Failed to embed batch with Gemini embeddings: {e}")
                    raise
        raise RuntimeError("Failed to embed batch with Gemini embeddings after retries")
    else:
        return _active_model.encode(batch, show_progress_bar=False).tolist()
    

def _embed_text(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using the active embedding model"""
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        with logfire.span("embed batch", model = _model_type, start = i, size = len(batch)):
            embeddings = _embed_batch(batch)
            all_embeddings.extend(embeddings)
    return all_embeddings


def _embed_query(query: str) -> list[float]:
    """Embed a single query using the active embedding model"""
    _init()
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    else:
        return _active_model.encode([query], show_progress_bar=False)[0].tolist()