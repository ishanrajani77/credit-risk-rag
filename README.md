# Credit Risk & Regulatory RAG Assistant

A hybrid-search RAG system that answers questions about RBI (Reserve Bank of India)
credit risk and fraud regulations — grounded, cited, and evaluated for faithfulness,
not just "looks right."

## Why this project

This project follows a natural progression, not a finance-specific interest.
After building a classical ML credit risk model, the logical next step was
deep learning, then transfer learning — and RAG is the most common practical
application of those concepts in production today. This project exists to get
genuine, hands-on fluency with the mechanics of a real RAG system: hybrid
search (BM25 keyword search fused with dense semantic search via Reciprocal
Rank Fusion), chunking strategy, how embedding models represent text, and how
an LLM actually consumes retrieved context to generate a grounded, cited
answer.

The RBI regulatory domain was a practical choice, not the point of the
project — it let me reuse real documents and some domain familiarity from an
earlier credit risk project, rather than building over generic tech docs or
toy data. The retrieval and generation techniques here are domain-agnostic;
the same pipeline works over any document corpus.

## Architecture

1. **Ingestion** — 6 real RBI Master Directions (IRAC, Stressed Assets Resolution,
   Credit Risk Management, Fraud Risk Management, Wilful Defaulters, Concentration
   Risk), text extracted with `pypdf`
2. **Chunking** — fixed-size (300 words, 50-word overlap), page-aware
3. **Hybrid retrieval** — dense (local `sentence-transformers` embeddings + ChromaDB)
   fused with sparse (BM25 keyword search) via Reciprocal Rank Fusion
4. **Generation** — Llama 3.3 70B (via Groq), grounded strictly in retrieved context,
   required to cite sources and admit when context is insufficient
5. **Evaluation** — 8-question golden dataset, manually verified for retrieval hits,
   faithfulness (claims traced back to actual retrieved text, not model knowledge),
   and citation accuracy
6. **API** — FastAPI `/ask` endpoint wrapping the full pipeline

## Tech stack

Python 3.11, `uv` (package management), `pypdf`, `chromadb`, `rank_bm25`,
`sentence-transformers` (local embeddings — no API cost), Groq (Llama 3.3 70B for
generation), FastAPI

## Running it

\`\`\`bash
uv venv rag-project-env --python 3.11
source rag-project-env/bin/activate
uv pip install -r requirements.txt
# add TOGETHER_API_KEY / GROQ_API_KEY to a .env file
python src/app.py
\`\`\`

\`\`\`bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a Special Mention Account?"}'
\`\`\`

## Evaluation results

8/8 golden questions retrieved the correct source document. All 8 generated answers
were manually verified as faithful — every claim traced back to actual retrieved
text, cross-checked against source paragraph numbers. No hallucinated figures found
on manual review, including two answers that initially looked suspicious (a
₹5 crore reporting threshold and an SMA-0/1/2 day breakdown) and were confirmed
genuinely grounded in retrieved text, not model background knowledge.

## Known limitation (found via manual testing, not the golden eval set)

A query phrased naturally ("What is a Special Mention Account?") failed to retrieve
the correct chunk via *either* dense or sparse search, despite the term appearing
in the corpus. Root-caused to two independent issues:
- BM25's tokenization is case- and punctuation-sensitive (`"Special"` ≠ `"special"`,
  `"Account?"` ≠ `"accounts"`), so exact keyword matching silently failed on the
  query's two most distinctive terms
- The relevant chunk's embedding was likely diluted by (a) surrounding unrelated
  content in a 300-word chunk, and (b) a garbled two-column table the PDF extractor
  misread as scrambled duplicate text

Documented rather than fixed, as a known scope boundary — see "Future improvements."

## Future improvements

- Lowercase + strip punctuation in BM25 tokenization (cheap, no-tradeoff fix)
- Table-aware chunking or PDF extraction to avoid the garbled-table issue
- Smaller chunk size to reduce dense-embedding dilution for narrow, rare terms
- Extend with a knowledge-graph layer (Neo4j) for structured cross-document
  reasoning — natural next step, not yet built