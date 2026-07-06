"""Voyage-Context-4 File Embedder and Chunker.

Processes a local directory, chunks and embeds file contents with the
voyage-context-4 model, and uploads the results to a MongoDB Atlas cluster.
"""

import argparse
import os
from pathlib import Path

import httpx
import numpy as np
import spacy
from openai import BadRequestError, OpenAI
from pymongo import MongoClient
from pypdf import PdfReader
from tqdm import tqdm

DEFAULTS = {"database": "data", "collection": "files", "model": "voyage-context-4"}
# Atlas endpoint for Voyage.
DEFAULT_VOYAGE_URL = "https://ai.mongodb.com/v1/embeddings"
# Model served by the Voyage contextualized embeddings endpoint (different API).
CONTEXTUALIZED_MODEL = "voyage-context-4"
MAX_CHUNK_CHARS = 2000
EMBED_BATCH_SIZE = 128
# The API caps each batch at 120000 tokens; keep headroom below that limit.
MAX_BATCH_TOKENS = 90000
# Conservative characters-per-token estimate used to keep batches under the cap.
CHARS_PER_TOKEN = 2


def load_dotenv(path=".env"):
    """Populate os.environ from a .env file without external dependencies."""
    env_file = Path(path)
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def parse_args():
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Embed and chunk a directory of files and upload to MongoDB Atlas."
    )
    parser.add_argument("--directory", default=os.getenv("DIRECTORY"),
                        help="Directory to process.")
    parser.add_argument("--atlas-uri", default=os.getenv("ATLAS_URI"),
                        help="MongoDB Atlas connection string.")
    parser.add_argument("--database", default=os.getenv("DATABASE", DEFAULTS["database"]),
                        help="Database to use.")
    parser.add_argument("--collection", default=os.getenv("COLLECTION", DEFAULTS["collection"]),
                        help="Collection to use.")
    parser.add_argument("--model", default=os.getenv("MODEL", DEFAULTS["model"]),
                        help="Embedding model to use.")
    parser.add_argument("--voyage-url", default=os.getenv("VOYAGE_URL", DEFAULT_VOYAGE_URL),
                        help="Voyage API URL (Atlas endpoint for Voyage).")
    args = parser.parse_args()
    if not args.directory:
        parser.error("--directory is required (or set DIRECTORY in .env)")
    if not args.atlas_uri:
        parser.error("--atlas-uri is required (or set ATLAS_URI in .env)")
    return args


def build_chunker():
    """Return a lightweight spaCy pipeline that splits text into sentences."""
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    nlp.max_length = 5_000_000
    return nlp


def chunk_text(nlp, text, max_chars=MAX_CHUNK_CHARS):
    """Group sentences into chunks no larger than max_chars characters."""
    text = text.strip()
    if not text:
        return []
    if len(text) > nlp.max_length:
        text = text[: nlp.max_length]
    doc = nlp(text)
    chunks, current = [], ""
    for sent in doc.sents:
        sentence = sent.text.strip()
        if not sentence:
            continue
        if current and len(current) + len(sentence) + 1 > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def voyage_api_key():
    """Return the API key used for Voyage/OpenAI-compatible requests."""
    return os.getenv("VOYAGE_API_KEY") or os.getenv("OPENAI_API_KEY")


def build_client(model, voyage_url=DEFAULT_VOYAGE_URL):
    """Create an OpenAI-compatible client for the requested embedding model."""
    if model.startswith("voyage"):
        # The OpenAI client appends "/embeddings", so strip it from the base URL.
        base_url = voyage_url.rstrip("/")
        if base_url.endswith("/embeddings"):
            base_url = base_url[: -len("/embeddings")]
        return OpenAI(api_key=voyage_api_key(), base_url=base_url)
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def batch_chunks(chunks):
    """Group chunks into batches bounded by chunk count and estimated tokens."""
    batch, batch_tokens = [], 0
    for chunk in chunks:
        tokens = max(1, len(chunk) // CHARS_PER_TOKEN)
        if batch and (len(batch) >= EMBED_BATCH_SIZE
                      or batch_tokens + tokens > MAX_BATCH_TOKENS):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(chunk)
        batch_tokens += tokens
    if batch:
        yield batch


def embed_batch(client, model, batch):
    """Embed a single batch, splitting and retrying if it exceeds the token cap."""
    try:
        response = client.embeddings.create(model=model, input=batch)
    except BadRequestError as error:
        if len(batch) > 1 and "TOO_MANY_TOKENS_IN_BATCH" in str(error):
            mid = len(batch) // 2
            return (embed_batch(client, model, batch[:mid])
                    + embed_batch(client, model, batch[mid:]))
        raise
    return [np.asarray(item.embedding, dtype=float).tolist() for item in response.data]


def embed_chunks(client, model, chunks):
    """Embed chunks in batches and return them as plain float lists."""
    embeddings = []
    for batch in batch_chunks(chunks):
        embeddings.extend(embed_batch(client, model, batch))
    return embeddings


def embed_batch_contextualized(api_key, url, model, batch):
    """Embed one batch via the contextualized endpoint, splitting on token overflow."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"inputs": [batch], "model": model, "input_type": "document"}
    response = httpx.post(url, json=payload, headers=headers, timeout=120.0)
    if (response.status_code == 400 and len(batch) > 1
            and "token" in response.text.lower()):
        mid = len(batch) // 2
        return (embed_batch_contextualized(api_key, url, model, batch[:mid])
                + embed_batch_contextualized(api_key, url, model, batch[mid:]))
    if response.status_code >= 400:
        raise RuntimeError(
            f"Contextualized request failed ({response.status_code}): {response.text}")
    document = sorted(response.json()["data"][0]["data"],
                      key=lambda item: item.get("index", 0))
    return [np.asarray(item["embedding"], dtype=float).tolist() for item in document]


def embed_chunks_contextualized(api_key, url, model, chunks):
    """Embed chunks via the Voyage contextualized embeddings endpoint."""
    embeddings = []
    for batch in batch_chunks(chunks):
        embeddings.extend(embed_batch_contextualized(api_key, url, model, batch))
    return embeddings


def extract_pdf_text(path):
    """Extract text from a PDF file, skipping pages that fail to parse."""
    try:
        reader = PdfReader(str(path))
    except Exception:
        return ""
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts)


def extract_text(path):
    """Extract text from a file of any type; return "" for binary/unreadable files."""
    if path.suffix.lower() == ".pdf":
        return extract_pdf_text(path)
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    # Skip files that look binary (contain NUL bytes).
    if b"\x00" in data:
        return ""
    return data.decode("utf-8", errors="ignore")


def iter_files(root):
    """Return all files found recursively under root."""
    return [p for p in sorted(root.rglob("*")) if p.is_file()]


def main():
    args = parse_args()
    nlp = build_chunker()
    contextualized = args.model == CONTEXTUALIZED_MODEL
    client = None if contextualized else build_client(args.model, args.voyage_url)
    api_key = voyage_api_key() if contextualized else None
    mongo = MongoClient(args.atlas_uri)
    collection = mongo[args.database][args.collection]

    root = Path(args.directory).expanduser().resolve()
    files = iter_files(root)
    if not files:
        print(f"No files found in {root}")
        mongo.close()
        return

    total_docs = 0
    for path in tqdm(files, desc="Processing files", unit="file"):
        text = extract_text(path)
        if not text.strip():
            continue
        chunks = chunk_text(nlp, text)
        if not chunks:
            continue
        if contextualized:
            embeddings = embed_chunks_contextualized(
                api_key, args.voyage_url, args.model, chunks)
        else:
            embeddings = embed_chunks(client, args.model, chunks)
        documents = [
            {
                "file_path": str(path.relative_to(root)),
                "file_name": path.name,
                "chunk_index": index,
                "text": chunk,
                "embedding": embedding,
                "model": args.model,
            }
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        collection.insert_many(documents)
        total_docs += len(documents)

    print(f"Uploaded {total_docs} chunk(s) to {args.database}.{args.collection}")
    mongo.close()


if __name__ == "__main__":
    main()
