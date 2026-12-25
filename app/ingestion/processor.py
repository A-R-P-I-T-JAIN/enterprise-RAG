
import os
import sys
import uuid
import json
import logfire

from pinecone import Pinecone, ServerlessSpec

from app.config import settings
from app.services.retrieval.embeddings import _embed_text, get_embedding_dim
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text

logfire.configure(service_name="enterprise-ingestion-service")

# Local folder for parsed and chunked JSON metadata
PROCESSED_DATA_DIR = "processed_data"

# Initialize Pinecone
pinecone_client = Pinecone(
    api_key=settings.PINECONE_API_KEY
)

# Initialized after ensuring the index exists
pinecone_index = None

# Pinecone upsert batches
UPSERT_BATCH_SIZE = 100


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON locally."""

    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)

    # Avoid collisions and unsafe filename characters
    safe_filename = os.path.basename(filename)
    dest = os.path.join(folder, f"{safe_filename}.json")

    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return dest


def ensure_pinecone_index():
    """
    Create the Pinecone index if it does not exist.
    Validate the embedding dimension against an existing index.
    """

    global pinecone_index

    index_name = settings.PINECONE_INDEX
    dimension = get_embedding_dim()

    existing_indexes = pinecone_client.list_indexes().names()

    if index_name not in existing_indexes:

        pinecone_client.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.PINECONE_CLOUD,
                region=settings.PINECONE_REGION,
            ),
        )

        logfire.info(
            f"Created Pinecone index '{index_name}' "
            f"with dimension {dimension}."
        )

    else:
        # Check existing index dimension
        description = pinecone_client.describe_index(index_name)

        if description.dimension != dimension:
            raise ValueError(
                f"Pinecone dimension mismatch: "
                f"Index={description.dimension}, "
                f"Embedding model={dimension}"
            )

        logfire.info(f"Pinecone index '{index_name}' already exists.")

    pinecone_index = pinecone_client.Index(index_name)


def upsert_embeddings(chunks: list, embeddings: list, filename: str, source_type: str):
    """Upload embeddings to Pinecone in batches."""

    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunk/embedding mismatch: {len(chunks)} chunks, "
            f"{len(embeddings)} embeddings."
        )

    if pinecone_index is None:
        raise RuntimeError("Pinecone index has not been initialized.")

    vectors = []

    for chunk, vector in zip(chunks, embeddings):

        vectors.append({
            "id": str(uuid.uuid4()),
            "values": vector,
            "metadata": {
                "text": chunk,
                "source": filename,
                "source_type": source_type,
            },
        })

    # Upload in batches
    for i in range(0, len(vectors), UPSERT_BATCH_SIZE):

        batch = vectors[i:i + UPSERT_BATCH_SIZE]

        pinecone_index.upsert(
            vectors=batch,
            namespace=settings.PINECONE_NAMESPACE,
        )

        logfire.info(
            f"Uploaded batch of {len(batch)} vectors to Pinecone."
        )

    logfire.info(
        f"Successfully indexed {len(vectors)} vectors "
        f"from {filename}."
    )


def process_file(file_path: str, filename: str, source_type: str):
    """Parse → chunk → save locally → embed → index in Pinecone."""

    with logfire.span("Processing File", file=filename, source=source_type):

        try:
            # 1. Extract text
            ext = filename.lower().rsplit(".", 1)[-1]

            if ext == "pdf":
                full_text = parse_pdf(file_path)

            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)

            elif ext == "txt":
                full_text = parse_text(file_path)

            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office
                full_text = parse_office(file_path)

            else:
                logfire.warning(
                    f"Skipping unsupported file type: {filename}"
                )
                return

            if not full_text or not full_text.strip():
                logfire.warning(
                    f"No text extracted from {filename} — skipping."
                )
                return

            # 2. Chunk text
            chunks = chunk_text(full_text)

            if not chunks:
                logfire.warning(f"No chunks generated for {filename}.")
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }

            local_path = save_processed_locally(
                processed_data,
                source_type,
                filename,
            )

            logfire.info(f"Saved processed data → {local_path}")

            # 4. Generate embeddings and index in Pinecone
            with logfire.span("Vectorizing & Indexing"):

                embeddings = _embed_text(chunks)

                upsert_embeddings(
                    chunks,
                    embeddings,
                    filename,
                    source_type,
                )

        except Exception as e:
            logfire.exception(
                f"Failed to process {filename}: {e}"
            )


def process_directory(dir_path: str, source_type: str):
    """Process every file in a directory."""

    with logfire.span(
        "Scanning Directory",
        path=dir_path,  
        source=source_type,
    ):

        files = [
            f for f in os.listdir(dir_path)
            if os.path.isfile(os.path.join(dir_path, f))
        ]

        logfire.info(
            f"Found {len(files)} files in {dir_path}."
        )

        for filename in files:

            process_file(
                os.path.join(dir_path, filename),
                filename,
                source_type,
            )


def run_universal_ingestion(
    base_dir: str,
    explicit_source_type: str = None,
    wipe: bool = False,
):
    """
    Scan base_dir, map sub-folders to source types,
    and ingest all documents.

    --wipe deletes all vectors in the configured Pinecone namespace.
    It does not delete the Pinecone index.
    """

    with logfire.span(
        "Universal Ingestion Started",
        base_directory=base_dir,
    ):

        # 1. Ensure Pinecone index exists
        ensure_pinecone_index()

        # 2. Wipe namespace if requested
        if wipe:

            with logfire.span("Wiping Pinecone Namespace"):

                pinecone_index.delete(
                    delete_all=True,
                    namespace=settings.PINECONE_NAMESPACE,
                )

                logfire.info(
                    f"Deleted all vectors from namespace "
                    f"'{settings.PINECONE_NAMESPACE}'."
                )

        # 3. Identify subdirectories
        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
        ]

        # 4. Process files
        if not subdirs:

            if explicit_source_type:
                source_type = explicit_source_type

            else:
                base_name = os.path.basename(
                    os.path.normpath(base_dir)
                ).lower()

                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )

            logfire.info(
                f"No sub-folders found — processing "
                f"'{base_dir}' as '{source_type}'."
            )

            process_directory(base_dir, source_type)

        else:

            for subdir in subdirs:

                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )

                process_directory(
                    os.path.join(base_dir, subdir),
                    source_type,
                )


if __name__ == "__main__":

    # Usage:
    # python -m app.ingestion.processor DATA --wipe
    # python -m app.ingestion.processor DATA/true_data true

    wipe_requested = "--wipe" in sys.argv

    clean_args = [
        arg for arg in sys.argv
        if arg != "--wipe"
    ]

    target_dir = (
        clean_args[1] if len(clean_args) > 1 else "DATA"
    )

    explicit_type = (
        clean_args[2] if len(clean_args) > 2 else None
    )

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    if not os.path.isdir(target_dir):
        print(f"Error: '{target_dir}' is not a directory.")
        sys.exit(1)

    run_universal_ingestion(
        target_dir,
        explicit_source_type=explicit_type,
        wipe=wipe_requested,
    )

    logfire.info("Ingestion job completed.")
