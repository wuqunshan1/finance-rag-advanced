from backend.bm25 import BM25Index
from backend.embeddings import EmbeddingClient
from backend.index_store import load_chunks, vector_search

# RRF 的平滑常数，沿用常见默认值
RRF_K = 60


def hybrid_retrieve(
    collection_name: str,
    question: str,
    top_k: int = 5,
    candidate_k: int = 12,
) -> list[dict]:
    chunks = load_chunks(collection_name)
    embedding_client = EmbeddingClient()
    query_embedding = embedding_client.embed_query(question)

    vector_results = vector_search(collection_name, query_embedding, top_k=candidate_k)
    bm25_results = BM25Index(chunks).search(question, top_k=candidate_k)

    return fuse_rrf(vector_results, bm25_results)[:top_k]


def fuse_rrf(vector_results: list[dict], bm25_results: list[dict]) -> list[dict]:
    """按两路检索的名次合并（Reciprocal Rank Fusion）。

    向量分和 BM25 分不在同一量纲。旧写法把只被一路找到的片段在另一路记 0 分，
    BM25 第 1 名也可能被挤出前 10；改为只看名次可以缓解。
    rerank_score 归一化到 0~1，两路都排第 1 时为 1。
    """
    fused: dict[str, dict] = {}

    for results in (vector_results, bm25_results):
        for rank, item in enumerate(results, start=1):
            entry = fused.setdefault(
                make_result_key(item),
                {"vector_score": 0.0, "vector_distance": None, "bm25_score": 0.0, "rerank_score": 0.0},
            )
            entry.update(item)
            entry["rerank_score"] += (RRF_K + 1) / (RRF_K + rank) / 2

    return sorted(fused.values(), key=lambda item: item["rerank_score"], reverse=True)


def make_result_key(item: dict) -> str:
    text = item["text"]
    return f'{item["source"]}:{item["page"]}:{text[:80]}'
