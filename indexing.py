from dotenv import load_dotenv
from file_reader import extract_paragraphs
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
import os 

load_dotenv() 
 # Load environment variables from .env file
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = InMemoryVectorStore(embedding)

chunks = extract_paragraphs("../pdfs/Penguins_ACL.pdf")
vector_store.add_texts(texts=chunks)

print(f"Indexed {len(chunks)} chunks from the PDF into the vector store.")