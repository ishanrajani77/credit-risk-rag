from pathlib import Path
from rank_bm25 import BM25Okapi
from chunking import chunk_text

def build_corpus():
    """
    Rebuilds all_chunks the same way embed_store.py does —
    returns the list of chunk dicts.
    """
    processed_dir = Path("data/processed")
    txt_files = list(processed_dir.glob("*.txt"))

    all_chunks = []
    for txt_path in txt_files:
        text = txt_path.read_text()
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "text": chunk,
                "source": txt_path.name,
                "chunk_id": i
            })
    return all_chunks


def main():
    all_chunks = build_corpus()

    # BM25Okapi needs the corpus pre-tokenized: a list of word-lists,
    # not a list of raw strings. Simplest tokenization: text.split()
    tokenized_corpus = [chunk["text"].split() for chunk in all_chunks]

    bm25 = BM25Okapi(tokenized_corpus)

    # Quick test: pick a real query and see what comes back
    query = "early recognition of financial distress"
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    # TODO: find the index of the highest score in `scores`,
    # then print that chunk's text and source, to sanity-check
    # that BM25 is returning something sensible
    top_index = scores.argmax()
    top_chunk = all_chunks[top_index]

    print(f"Top score: {scores[top_index]}")
    print(f"Source: {top_chunk['source']}")
    print(f"Text:\n{top_chunk['text']}")


if __name__ == "__main__":
    main()