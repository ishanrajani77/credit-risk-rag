import os
from pathlib import Path
import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from chunking import chunk_text

from dotenv import load_dotenv
load_dotenv()


# key = os.environ["TOGETHER_API_KEY"]
# print(f"Key length: {len(key)}, starts with: {key[:6]}, ends with: {key[-4:]}")

# client = OpenAI(
#     api_key=os.environ["TOGETHER_API_KEY"],
#     base_url="https://api.together.xyz/v1",
# )

model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embedding(text):
    """
    Calls Together's embedding endpoint on `text`, returns the vector (a list of floats).
    """
    # TODO: call client.embeddings.create(model=..., input=text)
    # Together's embedding model name: "togethercomputer/m2-bert-80M-8k-retrieval"
    # The response object has a structure like response.data[0].embedding
    embedding = model.encode(text)
    return embedding.tolist()
    
    

def main():
    # TODO: recreate all_chunks the same way chunk.py did (loop over
    # data/processed/*.txt, chunk each, build the same dict structure)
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

    print(f"Total chunks to embed: {len(all_chunks)}")

    chroma_client = chromadb.PersistentClient(path="data/chroma_db")
    collection = chroma_client.get_or_create_collection(name="rbi_docs")

    # TODO: for each chunk in all_chunks:
    #   - get its embedding using get_embedding()
    #   - call collection.add(...) with the embedding, the text, metadata, and a unique id
    for chunk in all_chunks:
        embedding = get_embedding(chunk["text"])
        unique_id = f"{chunk['source']}_{chunk['chunk_id']}"

        collection.add(
            ids=[unique_id],
            embeddings=[embedding],
            documents=[chunk["text"]],
            metadatas=[{"source": chunk["source"], "chunk_id": chunk["chunk_id"]}]
        )


    print(f"Stored {collection.count()} chunks in ChromaDB")

if __name__ == "__main__":
      main()