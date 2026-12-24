from langchain.tools import tool
from RAG1.indexing import vector_store


last_retrieved_context = []

@tool
def collection_info(query: str) -> str:
    """Search the PDF for information relevant to the user's question."""
    docs = vector_store.similarity_search(query, k=3)

    last_retrieved_context.clear()
    for doc in docs:
        last_retrieved_context.append(doc.page_content)

    return "\n\n".join(last_retrieved_context)