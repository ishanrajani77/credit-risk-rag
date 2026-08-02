import os
from dotenv import load_dotenv
from openai import OpenAI
from retrieve import dense_search, sparse_search, reciprocal_rank_fusion, all_chunks

load_dotenv()

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
# Build a lookup so we can go from unique_id back to actual chunk text
chunk_lookup = {}
for chunk in all_chunks:
    unique_id = f"{chunk['source']}_{chunk['chunk_id']}"
    chunk_lookup[unique_id] = chunk

def get_top_chunks(query, top_n=5):
    """
    Runs the full hybrid pipeline and returns the top_n chunk dicts
    (not just ids) for use in the prompt.
    """
    dense_ids = dense_search(query)
    sparse_ids = sparse_search(query)
    fused = reciprocal_rank_fusion(dense_ids, sparse_ids)

    # TODO: fused is a list of (unique_id, score) tuples, best-first.
    # Take the top `top_n` unique_ids, look each one up in `chunk_lookup`,
    # and return a list of the actual chunk dicts (not ids, not scores).
    top_ids = [doc_id for doc_id, score in fused[:top_n]]
    top_chunks = [chunk_lookup[doc_id] for doc_id in top_ids]
    return top_chunks

def build_prompt(query, chunks):
    """
    Builds the actual prompt string sent to the LLM, including
    retrieved context and instructions to cite sources.
    """
    # TODO: build a string like:
    # "Context:\n[Source: X] <chunk text>\n\n[Source: Y] <chunk text>\n\n...
    #  Question: <query>
    #  Answer using ONLY the context above. Cite the source for each claim."
    context_parts = []
    for chunk in chunks:
        context_parts.append(f"[Source: {chunk['source']}]\n{chunk['text']}")
    context = "\n\n".join(context_parts)
    prompt = f"""Context:
{context}

Question: {query}

Answer using ONLY the information in the context above. If the context doesn't contain enough information to answer, say so explicitly. Cite the source document for each claim you make."""
    return prompt


# def generate_answer(query):
#     chunks = get_top_chunks(query)
#     prompt = build_prompt(query, chunks)

#     response = client.chat.completions.create(
#         model="llama-3.3-70b-versatile",
#         messages=[
#             {"role": "user", "content": prompt}
#         ]
#     )

#     return response.choices[0].message.content

def generate_answer_from_chunks(query, chunks):
    prompt = build_prompt(query, chunks)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def generate_answer(query):
    chunks = get_top_chunks(query)
    return generate_answer_from_chunks(query, chunks)


if __name__ == "__main__":
    query = "early recognition of financial distress"
    chunks = get_top_chunks(query)
    answer = generate_answer(query)
    print(answer)