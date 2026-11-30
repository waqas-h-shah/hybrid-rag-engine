# Hybrid RAG Engine

Production-style retrieval-augmented generation with lexical and dense search, reciprocal rank fusion, a pluggable reranker, and answers that cite the chunks they came from. The default stack is deterministic and runs offline, so CI never needs an API key. Swap in OpenAI embeddings, an OpenAI-compatible chat model, a cross-encoder, or Qdrant without changing call sites.

## Architecture

```mermaid
flowchart LR
  docs[Markdown, text, JSON] --> load[Loaders]
  load --> chunk[Heading-aware chunker]
  chunk --> bm25[BM25+ index]
  chunk --> embed[Embedder]
  embed --> store[Vector store]
  query[Question] --> bm25
  query --> embed
  bm25 --> rrf[Weighted RRF]
  store --> rrf
  rrf --> rerank[Reranker]
  rerank --> gen[Grounded generator]
  gen --> verify[Citation verifier]
  verify --> out[Answer, citations, scores, latency]
```

Ingestion normalizes Markdown, plain text, and JSON into one document shape. JSON sections are rendered as Markdown headings. A recursive splitter keeps heading breadcrumbs on each chunk, packs on paragraph, line, sentence, and word boundaries, and overlaps whole units. Chunk ids are SHA-256 prefixes of document id, character span, and text, so the same input always yields the same id. Duplicate normalized text under the same headings is dropped. The lexicographically smaller document id wins.

Retrieval runs BM25+ and cosine search, fuses the two ranked lists, then reranks. Generation may only use the numbered chunks. A verifier checks that every `[n]` points at a retrieved chunk and that the sentence shares content tokens with that chunk.

`hybrid_rag.ports` defines the four extension points: `Embedder`, `VectorStore`, `Reranker`, and `Generator`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

hybrid-rag ingest data/sample_corpus
hybrid-rag query "How does AetherDB encrypt data at rest?"
hybrid-rag eval
hybrid-rag serve
```

`query` loads `.hybrid_rag/index.json` when it exists. With no index, it ingests `data/sample_corpus` if that directory is present.

Offline answer from the sample corpus:

```text
AetherDB encrypts data at rest with AES-256-GCM. [1]
```

`[1]` is the first chunk shown to the generator. The response also returns that chunk's id, document, source, and character span.

Set `OPENAI_API_KEY` to use OpenAI embeddings and chat. `HYBRID_RAG_EMBEDDING_PROVIDER=auto` and `HYBRID_RAG_GENERATOR=auto` select OpenAI when a key is present and the hash embedder plus extractive generator otherwise. Copy `.env.example` to `.env`. The reranker stays lexical unless you set `HYBRID_RAG_RERANKER` to `cross_encoder` or `llm`.

```bash
pip install -e ".[qdrant]"
docker compose --profile qdrant up --build
```

The API container preloads the sample corpus with the offline providers. To use Qdrant, set `HYBRID_RAG_VECTOR_STORE=qdrant`. The Qdrant service is behind the `qdrant` profile so a normal `docker compose up` stays in-process. Reindex recreates the collection.

## HTTP API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Process status, index size, active providers |
| `POST` | `/ingest` | Index inline documents or a directory under the ingest root |
| `POST` | `/query` | Answer, citations, retrieved chunks, grounding, latency |
| `POST` | `/eval/run` | Run the benchmark on a private engine |

`/eval/run` does not rebuild the live index. Directory paths must stay inside `HYBRID_RAG_INGEST_ROOT`.

```bash
curl -s localhost:8000/health

curl -s localhost:8000/ingest -H 'content-type: application/json' -d '{
  "documents": [{
    "id": "note",
    "content_type": "markdown",
    "tags": ["security"],
    "text": "# Note\n\nAetherDB encrypts data at rest with AES-256-GCM.\n"
  }]
}'

curl -s localhost:8000/query -H 'content-type: application/json' -d '{
  "question": "How does AetherDB encrypt data at rest?",
  "top_k": 5,
  "filters": {"tags": ["security"]}
}'
```

`filters` use equality for scalars. A list means the stored list must contain every value, so `{"tags": ["security"]}` keeps chunks tagged `security`. The same rules apply to the in-memory store and the Qdrant adapter.

`score` is the final-stage score. Sparse BM25, dense cosine, fusion, and rerank scores are returned separately because they are not on one scale. Latency is milliseconds for sparse search, dense search, fusion, rerank, generation, verification, and the total.

Errors use `{"error": {"code": "...", "message": "..."}}`. Validation failures are HTTP 422. Domain errors such as a path outside the ingest root are HTTP 400.

## Evaluation

`data/sample_corpus` is a six-document knowledge base for a fictional database, AetherDB: overview, query engine, security, operations, capacity planning, and the 2.4 release notes. `data/eval_questions.json` has 15 questions. A chunk is relevant when its text contains a gold phrase and its document is in the gold set. Each bundled question has exactly one relevant chunk, which the test suite asserts, so Recall@k is not inflated by duplicate passages.

On that corpus, with the hash embedder, BM25+, RRF, the lexical reranker, and the extractive generator (`k=5`, 15 chunks):

| Metric | Score |
| --- | ---: |
| Recall@5 | 1.000 |
| MRR | 1.000 |
| NDCG@5 | 1.000 |
| Citation precision | 1.000 |
| Faithfulness | 1.000 |
| Answer phrase recall | 1.000 |

Recall, MRR, and NDCG use binary passage relevance. NDCG's ideal list is the known relevant set truncated to k, not a re-sort of whatever was retrieved. Citation precision is the fraction of `[n]` markers whose index exists and whose sentence overlaps that chunk above the support threshold (default 0.34). Faithfulness is the fraction of substantive sentences supported by a valid citation. The fixed abstention string is fully grounded because it makes no claim. Answer phrase recall checks that the gold phrase actually appears in the answer, so a faithful abstention does not look like a hit.

Reproduce the table with `hybrid-rag eval` or `POST /eval/run`. Add `--output reports/eval.json` to write JSON and Markdown.

These numbers show the pipeline, fusion, citations, and metrics on a lexical benchmark. Gold phrases are distinctive on purpose. The hash embedder does not match synonyms. Point the OpenAI embedder at a larger corpus before treating a score as a model evaluation.

## Trade-offs

**Weighted RRF instead of mixing raw scores.** BM25 and cosine are not on the same scale. Min-max normalizing each list is brittle on a short candidate set. Reciprocal rank fusion only uses rank:

```text
score(d) = sum_i weight_i / (k + rank_i(d))
```

`HYBRID_RAG_RRF_K` defaults to 60. Weights default to 1 and 1. Ties break on chunk id.

**BM25+.** The score adds `delta` inside the IDF term (Lv and Zhai), so a matched term keeps a floor of `idf * delta` after TF saturation. IDF is the non-negative Lucene form. Query terms are unique: repeating a word in the question does not multiply the score. One tokenizer, with the same stopword list, feeds BM25, the hash embedder, the lexical reranker, and the citation check.

**Hash embedder versus a neural model.** `HashEmbedder` is a signed feature hash of sublinear TF-IDF, L2-normalized. It is deterministic, has no download, and is what CI runs. It will not retrieve a paraphrase that shares no tokens. `OpenAIEmbedder` calls `/embeddings` and requests `HYBRID_RAG_EMBEDDING_DIM` on models that support the `dimensions` parameter. Both implement the same `Embedder` protocol. The in-memory store is exact cosine. Qdrant is there when the index has to outlive the process. Full reindex recreates the Qdrant collection, which is the right call at this corpus size and the wrong call for a multi-million chunk index.

**Lexical reranker versus a cross-encoder.** The default reranker mixes query-term coverage, Jaccard overlap, and a small prior from the fused rank, then squashes that with a fixed logistic so scores sit in `(0, 1)` without a fitted model. `CrossEncoderReranker` adapts `sentence-transformers` and orders by the raw model score. `LLMReranker` asks for a JSON score list and falls back to the lexical reranker if the reply is unusable. Cross-encoders and LLM rerankers are more accurate on paraphrases and are not reproducible across providers, so they are opt-in.

**Extractive generator versus a chat model.** `TemplateGenerator` copies the sentences that cover the question and cites the chunk they came from. It cannot invent a fact that is not in the retrieved text. `OpenAIGenerator` uses a prompt that requires `[n]` citations and a fixed abstention sentence. Both outputs go through the same verifier. A high faithfulness score means the claims overlap the cited chunks. It does not mean the answer is complete. Phrase recall is reported separately for that reason.

**Dedup and offsets.** Dedup hashes the retrieval text, headings included, so the same paragraph under two headings is kept and a second copy of the same section is not. Character spans refer to the normalized document: frontmatter removed, JSON rendered to Markdown. They are not byte offsets into the original file.

**Concurrency.** Ingest and retrieval take a process lock so a rebuild cannot change the index mid-search. Generation runs after the lock is released, so an OpenAI call does not block another request from reading. This is one process, not a distributed index.

## Layout

```text
src/hybrid_rag/
  ingestion/     loaders, recursive chunker, dedup
  retrieval/     BM25+, hash and OpenAI embedders, memory and Qdrant stores, RRF, rerankers
  generation/    prompts, extractive and OpenAI generators, citation verifier
  eval/          metrics, dataset, runner
  api/           FastAPI app and schemas
  cli.py         ingest, query, eval, serve
data/sample_corpus/
data/eval_questions.json
```

## Development

```bash
make install
make lint     # ruff check, ruff format --check, mypy
make test     # pytest, no network and no API key
make eval
```

CI runs ruff, mypy, and pytest on Python 3.11 and 3.12. Tests force the hash embedder and the template generator. Optional extras are `qdrant` and `cross-encoder`. Nothing in the offline path calls an external API. An OpenAI key is used only when the embedder, generator, or LLM reranker is set to OpenAI.
