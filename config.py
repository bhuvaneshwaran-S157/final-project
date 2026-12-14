"""
Central configuration for the offline multimodal RAG system.
Override sensitive values via a .env file in the project root.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Ollama LLM ---
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

# --- Embeddings ---
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# --- Text chunking ---
CHUNK_SIZE: int = 512
CHUNK_OVERLAP: int = 80

# --- Vector store ---
CHROMA_DB_PATH: str = "./data/chroma_db"

# --- Document versioning ---
VERSIONS_DIR: str = os.getenv("VERSIONS_DIR", "./data/versions")
VERSION_REGISTRY_DB: str = os.getenv("VERSION_REGISTRY_DB", "./data/version_registry.db")

# --- Retrieval ---
TOP_K: int = 5
SUMMARY_TOP_K: int = 50  # chunks retrieved when a summary query is detected

# --- Ingestion limits ---
MAX_FILE_SIZE_MB: int = 50          # files larger than this are rejected
MIN_TRANSCRIPT_WORDS: int = 3       # audio transcripts shorter than this are treated as silence

# --- OCR ---
PYTESSERACT_PATH: str = os.getenv(
    "PYTESSERACT_PATH", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
