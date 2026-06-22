import os
from pathlib import Path

import chromadb
import litellm
from pypdf import PdfReader

EMBEDDING_MODEL = "openrouter/openai/text-embedding-3-small"

def semantic_search(query: str, top_k3 : int):
    backend = get_backend_with_loaded_chunks()

    result = backend.query(query_embeddings=embed([query]),n_results=top_k3)
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    return [
        {"id": doc_id, "text": text, "score": 1.0 / (1.0 + distance)}
        for doc_id, text, distance in zip(ids, documents, distances)
    ]

_collection = None
def get_backend_with_loaded_chunks():
    global _collection
    if _collection is None:
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(name="RAG_COLLECTION")
        chunks = load_data_chunks()
        if not chunks:
            raise RuntimeError(f"No document chunks loaded — check that the docs directory exists and PDFs are readable.")
        collection.upsert(
            ids=[doc["id"] for doc in chunks],
            documents=[doc["text"] for doc in chunks],
            embeddings=embed([doc["text"] for doc in chunks]),
            metadatas=[doc["metadata"] for doc in chunks]
        )
        _collection =collection
    return _collection

def load_data_chunks():
    document_chunks = []
    docs_dir = Path(__file__).parent.parent / "docs"
    for pdf_path in (docs_dir.glob("*.pdf")):
        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            document_chunks.append({
                "id": f"{pdf_path.stem}-p{page_num}",
                "text": text,
                "metadata": {"source": pdf_path.name, "page": page_num},
            })
    return document_chunks


def embed(text: list[str])->list[float]:
    text = [t for t in text if t and t.strip()]
    if not text:
        return []
    response = litellm.embedding(model=EMBEDDING_MODEL,
                                 input=text,
                                 api_key=os.getenv("OPENROUTER_API_KEY"))
    return [item["embedding"] for item in response.data]
