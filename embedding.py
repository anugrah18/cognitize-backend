import os
import json
import hashlib
from datetime import datetime, timezone
from dotenv import load_dotenv

from langchain_community.document_loaders import PyMuPDFLoader, WikipediaLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from utils.log import logger

# ---- Config ----
load_dotenv()
DOCS_FOLDER = "docs"
INDEX_FILE_NAME = os.path.join("embedded_index.json")
METADATA_FILE_NAME  = os.path.join("metadata.json")
CHROMA_DIR = "chroma_db"
OPENAPI_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

# ---- Constants ----
CHUNK_SIZE = 100
CHUNK_OVERLAP = 25


# ---- Index Management ----
def load_index(user_docs_dir):
    index_file = os.path.join(user_docs_dir, INDEX_FILE_NAME)
    if not os.path.exists(index_file):
        return {}
    with open(index_file, "r") as f:
        return json.load(f)

def save_index(index, user_docs_dir):
    index_file = os.path.join(user_docs_dir, INDEX_FILE_NAME)
    with open(index_file, "w") as f:
        json.dump(index, f, indent=2)

def get_metadata_hash(info: dict) -> str:
    metadata_str = json.dumps(info, sort_keys=True)
    return hashlib.sha256(metadata_str.encode("utf-8")).hexdigest()

def has_changed(concept: str, info: dict, index: dict) -> bool:
    current_hash = get_metadata_hash(info)
    return concept not in index or index[concept].get("hash") != current_hash

def mark_as_embedded(concept: str, info: dict, index: dict):
    index[concept] = {
        "hash": get_metadata_hash(info),
        "last_updated": datetime.now(timezone.utc).isoformat()
    }

# ---- Metadata ----
def load_metadata(user_docs_dir):
    metadata_file = os.path.join(user_docs_dir, METADATA_FILE_NAME)
    if not os.path.exists(metadata_file):
        return {}
    with open(metadata_file, "r") as f:
        return json.load(f)

# ---- Embedding Utilities ----
def load_pdf_and_split(filepath, concept):
    loader = PyMuPDFLoader(filepath)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.metadata["source"] = os.path.basename(filepath)
        chunk.metadata["source_type"] = "pdf"
        chunk.metadata["concept"] = concept

    return chunks

def load_wikipedia_and_split(title, concept):
    loader = WikipediaLoader(query=title, lang="en", load_max_docs=1)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)

    for chunk in chunks:
        chunk.metadata["source"] = title
        chunk.metadata["source_type"] = "wikipedia"
        chunk.metadata["concept"] = concept

    return chunks

def embed_and_store(chunks, embedding_model,persist_dir):
    Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_dir
    )

def ensure_json_file(file_path):
    if not os.path.exists(file_path):
        with open(file_path, "w") as f:
            json.dump({}, f, indent=2)
        logger.info(f"Created empty JSON file: {file_path}")

# ---- Main Embedding Pipeline ----
def embed_docs(user_id: str):
    # Build user-specific base directory
    user_base_dir = user_id
    # Full user docs directory: user_id/docs
    user_docs_dir = os.path.join(user_base_dir, DOCS_FOLDER)
    # Full user chroma directory: user_id/chroma_db
    user_chroma_dir = os.path.join(user_base_dir, CHROMA_DIR)

    # Create directories if not exist
    os.makedirs(user_docs_dir, exist_ok=True)
    os.makedirs(user_chroma_dir, exist_ok=True)

    # Ensure embedded_index.json and metadata.json exist (empty dict if missing)
    ensure_json_file(os.path.join(user_docs_dir, INDEX_FILE_NAME))
    ensure_json_file(os.path.join(user_docs_dir, METADATA_FILE_NAME))

    embedding_model = OpenAIEmbeddings(model=EMBEDDING_MODEL, openai_api_key=OPENAPI_KEY)
    metadata = load_metadata(user_docs_dir)
    index = load_index(user_docs_dir)

    for concept, info in metadata.items():
        if not has_changed(concept, info, index):
            logger.info(f"Skipping unchanged: {concept}")
            continue

        logger.info(f"Embedding: {concept}")

        # PDFs
        for pdf_file in info.get("pdf", []):
            pdf_path = os.path.join(user_docs_dir, pdf_file)
            if os.path.exists(pdf_path):
                chunks = load_pdf_and_split(pdf_path, concept)
                embed_and_store(chunks, embedding_model, user_chroma_dir)
                logger.info(f"Embedded PDF: {pdf_file}")
            else:
                logger.info(f"Missing PDF: {pdf_file}")

        # Wikipedia
        for wiki_title in info.get("wikipedia", []):
            try:
                chunks = load_wikipedia_and_split(wiki_title, concept)
                embed_and_store(chunks, embedding_model, user_chroma_dir)
                logger.info(f"Embedded Wikipedia: {wiki_title}")
            except Exception as e:
                logger.info(f"Failed to embed Wikipedia ({wiki_title}): {e}")

        logger.info(f"YouTube links noted, but not embedded")

        mark_as_embedded(concept, info, index)
        logger.info(f"Done: {concept}\n")

    save_index(index, user_docs_dir)

#
# if __name__ == "__main__":
#     embed_docs("user124")