from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path

from .file_reader import extract_paragraphs

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "pdfs" / "Penguins_ACL.pdf"

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = InMemoryVectorStore(embedding)

chunks = extract_paragraphs(PDF_PATH)
vector_store.add_texts(texts=chunks)
print(f"Indexed {len(chunks)} chunks.")