"""Voyage-Context-4 File Embedder and Chunker.

Processes a local directory, chunks and embeds file contents with the
voyage-context-4 model, and uploads the results to a MongoDB Atlas cluster.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import spacy
import voyageai
from pymongo import MongoClient
from pypdf import PdfReader
from tqdm import tqdm
from voyageai.error import InvalidRequestError

DEFAULTS = {"database": "data", "collection": "files", "model": "voyage-context-4"}
# Atlas endpoint for Voyage.
DEFAULT_VOYAGE_URL = "https://ai.mongodb.com/v1/embeddings"
# Model served by the Voyage contextualized embeddings endpoint (different API).
CONTEXTUALIZED_MODEL = "voyage-context-4"
MAX_CHUNK_CHARS = 2000
EMBED_BATCH_SIZE = 128
# The API caps each batch at 120000 tokens; keep headroom below that limit.
MAX_BATCH_TOKENS = 90000
# Each contextualized request is one document capped at the model's 32000-token
# context window; keep headroom below that limit.
CONTEXTUALIZED_MAX_TOKENS = 28000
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


def split_oversized(sentence, max_chars):
    """Yield sentence pieces no longer than max_chars characters."""
    for start in range(0, len(sentence), max_chars):
        yield sentence[start:start + max_chars]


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
        for piece in split_oversized(sentence, max_chars):
            if current and len(current) + len(piece) + 1 > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def voyage_api_key():
    """Return the API key used for Voyage/OpenAI-compatible requests."""
    return os.getenv("VOYAGE_API_KEY") or os.getenv("OPENAI_API_KEY")


def build_voyage_base_url(voyage_url):
    """Reduce a full Voyage endpoint URL to the API base the client expects."""
    base_url = voyage_url.rstrip("/")
    for suffix in ("/contextualizedembeddings", "/embeddings"):
        if base_url.endswith(suffix):
            return base_url[: -len(suffix)]
    return base_url


def build_client(voyage_url=DEFAULT_VOYAGE_URL):
    """Create a Voyage client pointed at the configured (Atlas) endpoint."""
    return voyageai.Client(
        api_key=voyage_api_key(), base_url=build_voyage_base_url(voyage_url))


def batch_chunks(chunks, max_tokens=MAX_BATCH_TOKENS):
    """Group chunks into batches bounded by chunk count and estimated tokens."""
    batch, batch_tokens = [], 0
    for chunk in chunks:
        tokens = max(1, len(chunk) // CHARS_PER_TOKEN)
        if batch and (len(batch) >= EMBED_BATCH_SIZE
                      or batch_tokens + tokens > max_tokens):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(chunk)
        batch_tokens += tokens
    if batch:
        yield batch


def embed_batch(client, model, batch):
    """Embed a single batch, splitting and retrying if it exceeds the token cap."""
    try:
        result = client.embed(batch, model=model)
    except InvalidRequestError as error:
        if len(batch) > 1 and "token" in str(error).lower():
            mid = len(batch) // 2
            return (embed_batch(client, model, batch[:mid])
                    + embed_batch(client, model, batch[mid:]))
        raise
    return [np.asarray(vec, dtype=float).tolist() for vec in result.embeddings]


def embed_chunks(client, model, chunks):
    """Embed chunks in batches and return them as plain float lists."""
    embeddings = []
    for batch in batch_chunks(chunks):
        embeddings.extend(embed_batch(client, model, batch))
    return embeddings


def embed_batch_contextualized(client, model, batch):
    """Embed one batch via the contextualized endpoint, splitting on token overflow."""
    try:
        result = client.contextualized_embed(
            inputs=[batch], model=model, input_type="document")
    except InvalidRequestError as error:
        if len(batch) > 1 and "token" in str(error).lower():
            mid = len(batch) // 2
            return (embed_batch_contextualized(client, model, batch[:mid])
                    + embed_batch_contextualized(client, model, batch[mid:]))
        raise
    return [np.asarray(vec, dtype=float).tolist()
            for vec in result.results[0].embeddings]


def embed_chunks_contextualized(client, model, chunks):
    """Embed chunks via the Voyage contextualized embeddings endpoint."""
    embeddings = []
    for batch in batch_chunks(chunks, CONTEXTUALIZED_MAX_TOKENS):
        embeddings.extend(embed_batch_contextualized(client, model, batch))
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
    client = build_client(args.voyage_url)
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
            embeddings = embed_chunks_contextualized(client, args.model, chunks)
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
