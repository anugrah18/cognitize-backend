import os
import json
import hashlib
from datetime import datetime, timezone
from dotenv import load_dotenv

from langchain_community.document_loaders import PyMuPDFLoader, WikipediaLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# ---- Config ----
load_dotenv()
DOCS_FOLDER = "docs"
INDEX_FILE = os.path.join(DOCS_FOLDER, "embedded_index.json")
METADATA_FILE = os.path.join(DOCS_FOLDER, "metadata.json")
CHROMA_DIR = "chroma_db"
OPENAPI_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

# ---- Constants ----
CHUNK_SIZE = 100
CHUNK_OVERLAP = 25


# ---- Index Management ----
def load_index():
    if not os.path.exists(INDEX_FILE):
        return {}
    with open(INDEX_FILE, "r") as f:
        return json.load(f)

def save_index(index):
    with open(INDEX_FILE, "w") as f:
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
def load_metadata():
    if not os.path.exists(METADATA_FILE):
        return {}
    with open(METADATA_FILE, "r") as f:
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

def embed_and_store(chunks, embedding_model):
    Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DIR
    )

# ---- Main Embedding Pipeline ----
def embed_docs():
    embedding_model = OpenAIEmbeddings( model=EMBEDDING_MODEL, openai_api_key=OPENAPI_KEY)
    metadata = load_metadata()
    index = load_index()

    for concept, info in metadata.items():
        if not has_changed(concept, info, index):
            print(f"Skipping unchanged: {concept}")
            continue

        print(f"Embedding: {concept}")

        # PDFs
        for pdf_file in info.get("pdf", []):
            pdf_path = os.path.join(DOCS_FOLDER, pdf_file)
            if os.path.exists(pdf_path):
                chunks = load_pdf_and_split(pdf_path, concept)
                embed_and_store(chunks, embedding_model)
                print(f"Embedded PDF: {pdf_file}")
            else:
                print(f"Missing PDF: {pdf_file}")

        # Wikipedia
        for wiki_title in info.get("wikipedia", []):
            try:
                chunks = load_wikipedia_and_split(wiki_title, concept)
                embed_and_store(chunks, embedding_model)
                print(f"Embedded Wikipedia: {wiki_title}")
            except Exception as e:
                print(f"Failed to embed Wikipedia ({wiki_title}): {e}")

        # YouTube links are skipped from embedding (just external metadata)
        print(f"YouTube links noted, but not embedded")

        mark_as_embedded(concept, info, index)
        print(f"Done: {concept}\n")

    save_index(index)

# if __name__ == "__main__":
#     embed_docs()
