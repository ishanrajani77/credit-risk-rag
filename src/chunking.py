from pathlib import Path

def chunk_text(text, chunk_size=300, overlap=50):
    """
    Splits text into overlapping chunks of `chunk_size` words,
    each chunk overlapping the previous one by `overlap` words.
    Returns a list of chunk strings.
    """
    words= text.split()
    chunks=[]
    start=0
    step = chunk_size- overlap

    while start< len(words):
        chunk_words= words[start:start+chunk_size]
        chunk_str=" ".join(chunk_words)
        chunks.append(chunk_str)
        start+=step

    return chunks


def main():
    processed_dir = Path("data/processed")
    txt_files = list(processed_dir.glob("*.txt"))

    all_chunks=[]

    for txt_path in txt_files:
        text = txt_path.read_text()
        chunks = chunk_text(text)
        print(f"{txt_path.name}: {len(chunks)} chunks created")
        # (we'll save these properly once we get to embeddings —
        #  for now just confirm chunking works)

        for i, chunk in enumerate(chunks):
            chunk_dict={
                "text":chunk,
                "source": txt_path.name,
                "chunk_id":i
            }
            all_chunks.append(chunk_dict)

    print(f"Total chunks across all documents: {len(all_chunks)}")


if __name__ == "__main__":
    main()