from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ZIP_FILE = DATA_DIR / "agentic_ai_research_papers.zip"
PDF_DIR = DATA_DIR / "agentic_ai_research_papers"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
REPORTS_DIR = PROJECT_ROOT / "reports"

COLLECTION_NAME = "Research_Papers"
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-ada-002"

ENCODING_NAME = "cl100k_base"   # tokenizer used to measure chunk size
CHUNK_SIZE = 1000               # tokens per chunk
CHUNK_OVERLAP = 200             # tokens shared between two neighbouring chunks
TOP_K = 10                      # chunks retrieved per question