from pathlib import Path
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from chunking import chunk_text
from bm25_index import build_corpus

model = SentenceTransformer("all-MiniLM-L6-v2")

all_chunks = build_corpus()
tokenized_corpus = [chunk["text"].split() for chunk in all_chunks]
bm25 = BM25Okapi(tokenized_corpus)

chroma_client = chromadb.PersistentClient(path="data/chroma_db")
collection = chroma_client.get_or_create_collection(name="rbi_docs")


def dense_search(query, k=10):
    """
    Returns a list of unique_ids (e.g. 'source.txt_3'), ranked best-first,
    from ChromaDB's dense/semantic search.
    """
    query_embedding = model.encode(query).tolist()
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    # results["ids"] is a list of lists (one inner list per query) — 
    # since we only passed one query, you want results["ids"][0]
    return results["ids"][0]


def sparse_search(query, k=10):
    """
    Returns a list of unique_ids, ranked best-first, from BM25.
    """
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    # TODO: you need the *ranked* list of unique_ids here, not just the
    # top one like before. Look up `scores.argsort()` — it returns indices
    # that would sort the array ascending, so you'll need to reverse it
    # (look up slicing with [::-1]) and take the top k.
    # For each index, build the same unique_id format used in embed_store.py:
    # f"{chunk['source']}_{chunk['chunk_id']}"
    top_indices = scores.argsort()[::-1][:k]

    ranked_ids = []
    for i in top_indices:
        chunk = all_chunks[i]
        unique_id = f"{chunk['source']}_{chunk['chunk_id']}"
        ranked_ids.append(unique_id)

    return ranked_ids
    


def reciprocal_rank_fusion(dense_ids, sparse_ids, k=60):
    """
    Combines two ranked lists into one fused ranking using RRF.
    Returns a list of (unique_id, fused_score), sorted best-first.
    """
    # TODO: for each id, wherever it appears in dense_ids, add 1/(k + rank)
    # to its score (rank is its position, 0-indexed, in that list).
    # Do the same for sparse_ids. An id might appear in one list, both,
    # or (rarely, given k=10 out of 302 chunks) neither.
    # A dictionary mapping unique_id -> running total score works well here.
    scores = {}

    for rank, doc_id in enumerate(dense_ids):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    for rank, doc_id in enumerate(sparse_ids):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused


if __name__ == "__main__":
    query = "What is a Special Mention Account?"
    dense_ids = dense_search(query)
    print("Dense results:", dense_ids)

    sparse_ids = sparse_search(query)
    print("Sparse results:", sparse_ids)

    # fused = reciprocal_rank_fusion(dense_ids, sparse_ids)
    # print("Fused results:", fused)