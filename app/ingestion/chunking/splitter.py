from typing import List
import logfire


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """Split text into chunks of a specified size."""
    with logfire.span("Chunking text", chunk_size=chunk_size):
        if not text.strip():
            return []
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""
        for para in paragraphs:
            if len(current_chunk) + len(para) + 2 <= chunk_size:
                current_chunk += (para + "\n\n")
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = para + "\n\n"
                
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
            
        valid_chunks = [chunk for chunk in chunks if chunk.strip()]
        logfire.info(f"Chunked text into {len(valid_chunks)} chunks.")
        return valid_chunks