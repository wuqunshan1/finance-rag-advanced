import json
from pathlib import Path

import chromadb

from backend.config import CHROMA_DIR, INDEX_DIR


def get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(collection_name: str):
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection(collection_name: str) -> None:
    client = get_chroma_client()
    try:
        client.delete_collection(collection_name)
    except ValueError:
        pass


def add_chunks(
    collection_name: str,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> None:
    collection = get_collection(collection_name)
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {
                "page": chunk["page"],
                "source": chunk["source"],
            }
            for chunk in chunks
        ],
        embeddings=embeddings,
    )


def vector_search(collection_name: str, query_embedding: list[float], top_k: int) -> list[dict]:
    collection = get_collection(collection_name)
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        similarity = 1 / (1 + float(distance))
        matches.append(
            {
                "id": f'{metadata["source"]}-p{metadata["page"]}-{hash(document)}',
                "text": document,
                "page": metadata["page"],
                "source": metadata["source"],
                "vector_distance": float(distance),
                "vector_score": similarity,
            }
        )
    return matches


def chunks_path(collection_name: str) -> Path:
    return INDEX_DIR / f"{collection_name}.json"


def save_chunks(collection_name: str, chunks: list[dict]) -> None:
    chunks_path(collection_name).write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_chunks(collection_name: str) -> list[dict]:
    path = chunks_path(collection_name)
    if not path.exists():
        raise FileNotFoundError(f"No chunk index found for {collection_name}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_indexes() -> list[str]:
    return sorted(path.stem for path in INDEX_DIR.glob("*.json"))
