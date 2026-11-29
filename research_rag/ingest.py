import zipfile
from collections import Counter
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import settings


def extract_papers() -> Path:
    """Unzip the papers once; return the folder that holds the PDFs."""
    if not settings.PDF_DIR.is_dir() or not any(settings.PDF_DIR.glob("*.pdf")):
        if not settings.ZIP_FILE.is_file():
            raise FileNotFoundError(f"{settings.ZIP_FILE} not found.")
        with zipfile.ZipFile(settings.ZIP_FILE) as zf:
            zf.extractall(settings.DATA_DIR)
    return settings.PDF_DIR


def list_pdfs() -> list[Path]:
    return sorted(settings.PDF_DIR.glob("*.pdf"))


def load_pages() -> list[Document]:
    """Load every PDF; one Document per page."""
    pages = []
    for pdf in list_pdfs():
        pages.extend(PyPDFLoader(str(pdf)).load())
    return pages


def empty_pages_per_file(pages: list[Document]) -> Counter:
    """Count pages with no extractable text (e.g. scanned images), per file."""
    return Counter(Path(p.metadata["source"]).name for p in pages if not p.page_content.strip())


def split_pages(pages: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=settings.ENCODING_NAME,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    return splitter.split_documents([p for p in pages if p.page_content.strip()])


def build_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.EMBEDDING_MODEL)


def build_vectorstore(chunks: list[Document]) -> Chroma:
    """Embed the chunks and persist them, replacing any previous collection."""
    store = Chroma(
        collection_name=settings.COLLECTION_NAME,
        embedding_function=build_embeddings(),
        persist_directory=str(settings.CHROMA_DIR),
    )
    store.delete_collection()
    return Chroma.from_documents(
        chunks,
        build_embeddings(),
        collection_name=settings.COLLECTION_NAME,
        persist_directory=str(settings.CHROMA_DIR),
    )


def load_vectorstore() -> Chroma:
    """Open the collection created by build_vectorstore (no embedding calls)."""
    return Chroma(
        collection_name=settings.COLLECTION_NAME,
        embedding_function=build_embeddings(),
        persist_directory=str(settings.CHROMA_DIR),
    )
