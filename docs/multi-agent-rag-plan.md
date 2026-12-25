# Multi-Agent RAG System · Loop Studio

**Project 2 · Repository review and proposed delivery plan · 25 December 2026**
**Decision requested** · Approve a 12-hour implementation with a 3-hour reserve. Implementation starts after approval.

A reader should be able to upload a document, ask a question, and open the exact passage that supports the answer. If the document is silent, the system should say so. Loop Studio already implements ingestion, retrieval and agent orchestration. The first milestone is to make the evidence trustworthy through retries, follow-ups and repeated queries.

**Example acceptance demo** · Upload a two-page handbook with a 14-day return policy on page 2. Ask “How long do I have to return a purchase?” The answer should say “14 days [1]” with a card for `handbook.pdf`, page 2, and the original sentence. Ask “Who pays the postage?” when the handbook says nothing about postage. The system should say that the documents do not establish who pays. Clear the chat and confirm that the follow-up has lost its context, while the handbook remains searchable.

## 1. Repository review

Reviewed the default branches and source paths on 25 December 2026. The findings below come from static inspection. Runtime behavior, dependency resolution, answer quality and performance remain to be measured after approval.

- **Existing RAG application** · [Aksharma127/LLM-in-a-loop at fb574f5](https://github.com/Aksharma127/LLM-in-a-loop/tree/fb574f5f8bf22a4342118a627e516e8000b15ef7) contains Loop Studio. Its 51 tracked files include the FastAPI service, Streamlit client, LangGraph agents, Qdrant and BM25 search, model adapters, evaluation scripts and tests. This is the baseline for the review.
- **Repository supplied for this task** · [Fused-RMSNorm-Residual-CUDA-Kernel at bbf2d23](https://github.com/Aksharma127/Fused-RMSNorm-Residual-CUDA-Kernel/tree/bbf2d23bdf878f39563f43c92b70df22efc18bb8) has a one-line README on `main`. Both listed side branches also contain only a README. [Draft PR #1](https://github.com/Aksharma127/Fused-RMSNorm-Residual-CUDA-Kernel/pull/1) concerns the CUDA kernel. There is no RAG implementation in those trees.

**Proposed repository layout.** Keep this review in `docs/multi-agent-rag-plan.md` on a dedicated documentation branch of the linked CUDA repository. After approval, bring the reviewed Loop Studio revision into `projects/multi-agent-rag/` on a separate implementation branch, preserving its authorship, license information and source reference. Run all application commands relative to that directory. Keep CUDA builds and RAG dependencies independent. Treat the original Loop Studio repository as the review baseline and avoid parallel edits to both copies.

### What to retain

Keep the existing FastAPI endpoints, the three agent roles, the Streamlit chat and source cards, local MiniLM embeddings, Qdrant storage, BM25 keyword matching and weighted reciprocal rank fusion. The model router already separates fast classification from synthesis. The sample corpus, keyword evaluator and optional RAGAS evaluator give the project a starting point for measurement. [Service wiring](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/api/dependencies.py#L53-L99) · [Rank fusion](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/vectorstore/search.py#L210-L255) · [Model router](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/llm/router.py#L30-L82) · [Seed corpus](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/scripts/seed_data.py#L63-L107)

### Findings in priority order

**1. Repeated questions can receive a previous session's answer.** A response lookup runs before history is loaded. Redis keys use the question alone. On a hit the API supplies an empty source list, sets the critic verdict to pass and returns before appending history. Two people asking “What about the deadline?” after different conversations can receive the same answer. A later upload can also leave an old answer in circulation. Start by bypassing this cache. Keep a test that repeats the question in two distinct sessions. [Chat lookup](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/api/routes/chat.py#L61-L95) · [Cache write](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/api/routes/chat.py#L113-L133) · [Cache storage](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/memory/cache.py#L55-L80) · [Key](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/memory/cache.py#L124-L127)

**2. The first requested retry can end the graph.** The critic increments the retry count from 0 to 1. The outgoing edge then tests whether the count is less than 1. That condition is false, and the critic has already assigned the draft to the final answer. An unparseable verdict also defaults to pass. The next version should count actual second attempts, use the feedback to change retrieval and refuse to present an unresolved draft as verified. [Critic output](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/agents/critic.py#L99-L126) · [Retry edge](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/agents/graph.py#L113-L130) · [LangGraph routing semantics](https://docs.langchain.com/oss/python/langgraph/graph-api#conditional-edges)

**3. Citations lose their original identity.** A streamed PDF gets the source name `upload-stream`. Text uploads inherit a temporary path. The API drops page and chunk identifiers when it builds the source list. Two identical paragraphs from different files also share a point ID and a fusion key, so one source can replace the other. Preserve the filename, page and stable chunk ID from upload through the UI. [Upload](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/api/routes/ingest.py#L66-L89) · [PDF metadata](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/ingestion/loaders.py#L52-L79) · [Point ID](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/vectorstore/search.py#L73-L94) · [Fusion key](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/vectorstore/search.py#L231-L254) · [Response](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/api/routes/chat.py#L118-L126) · [Qdrant point semantics](https://qdrant.tech/documentation/manage-data/points/)

**4. Route labels overstate the evidence.** The planner offers live search, but the graph sends every non-retrieval route to a direct model call. The critic marks empty context as a pass. During document Q&A the critic sees just 300 characters per passage, while the writer sees the full passage. Distinguish direct replies, absent evidence and unavailable live search. Give the critic the same bounded evidence used for synthesis. [Planner](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/agents/planner.py#L24-L40) · [Routing](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/agents/graph.py#L90-L107) · [Critic context](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/agents/critic.py#L58-L74) · [Writer context](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/agents/retriever.py#L87-L108)

**5. Reset and persistence mean different things across layers.** The UI discards its local session ID. FastAPI has a separate delete endpoint and an in-process dictionary. Redis session helpers exist but the chat route uses its own buffer. Reset should clear that server buffer and the UI together. Document the single-worker lifetime. [Reset button](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/client/app.py#L145-L149) · [Delete endpoint](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/api/routes/chat.py#L154-L160) · [Redis helpers](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/memory/cache.py#L85-L108)

**6. The test suite can miss a broken graph or API.** Both endpoint tests contain only `pass`. The agent tests construct dictionaries. The basic evaluation checks routing and keywords, so it can accept a citation-free answer. Its result is printed without a failing process status. The RAGAS script expects source text, and the README's session-delete command leaves the response cache intact. Replace empty tests and use independently labelled evidence. [API tests](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/tests/test_api.py#L11-L27) · [Agent tests](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/tests/test_agents.py#L14-L38) · [Scoring](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/scripts/evaluate.py#L63-L86) · [RAGAS inputs](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/scripts/evaluate_ragas.py#L94-L108) · [Evaluation instructions](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/README.md#L181-L187)

**7. Setup and data handling need a defined boundary.** Compose provides Qdrant and Redis, while the app runs separately. The Dockerfile installs the package before copying source or the README. The evaluation extra omits the directly imported Hugging Face adapter. Upload paths create temporary files without visible cleanup. Web ingestion follows redirects, and the UI inserts source strings into HTML. Use the local file workflow for the demo, clean up uploads, render external text safely and turn off URL ingestion in this profile. [Compose](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/docker-compose.yml#L6-L38) · [Image build](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/Dockerfile#L12-L17) · [Extras](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/pyproject.toml#L52-L61) · [Judge imports](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/scripts/evaluate_ragas.py#L137-L155) · [Temporary PDF](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/ingestion/loaders.py#L58-L65) · [URL loading](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/ingestion/loaders.py#L97-L105) · [Source cards](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/client/app.py#L282-L296)

**8. Keyword retrieval has a silent coverage limit.** The BM25 builder reads one page of up to 10,000 points and discards the cursor. It can omit later passages while dense search still finds them. Follow the cursor to exhaustion and test with an artificially small page size. [BM25 build](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/vectorstore/search.py#L153-L179) · [Qdrant scroll API](https://api.qdrant.tech/api-reference/points/scroll-points)

## 2. Product scope and acceptance

The first release serves one researcher or developer using a local workspace. The reader needs to check a statement against a source. The developer needs a reproducible way to measure whether retrieval and review improved the answer. A session stores conversational context. All sessions intentionally search the same local document collection.

| User story | Minimum behavior | Proof of completion |
|---|---|---|
| I can add my notes and a text-based PDF. | Accept PDF, TXT and Markdown. Report the original name and indexed count. | A two-page PDF and a text file can be searched after restart. An exact repeat upload adds zero new points. |
| I can check a claim. | Number citations in the answer and show the supporting excerpt, source and location. | Each number resolves to the displayed passage. Two files sharing a sentence remain distinguishable. |
| I can ask a follow-up. | Rewrite a follow-up with that session's recent turns and show the sources used for the new answer. | Identical follow-up wording in two different histories uses the intended context in each. |
| I can tell when the answer is uncertain. | Provide a clear response when evidence is missing, verification fails or fresh web data is required. | The UI never labels those outcomes as a verified document answer. |
| I can clear my conversation. | Clear the active server history and local view, preserving indexed documents. | A new chat can still find a document and cannot rely on a previous turn. |
| I can evaluate the system. | Run deterministic checks without credentials and a separately labelled live demo. | The report includes failed cases, retrieval quality, citation checks, latency and model calls. |

**Release boundary.** Keep the existing UI and API, retrieval and three agents. Use one FastAPI worker, local Qdrant, CPU embeddings and hosted generation. Keep the answer cache disabled for the initial release. Retain Redis as an optional service. Restrict direct answers to greetings and simple non-document requests. Give ambiguous facts and follow-ups the document route. Support an explicit document mode so the reader can force evidence-based answers.

**Icebox.** Restore Redis answer caching once tests cover session isolation and corpus invalidation. Live web search and URL ingestion need a provider and rules for allowed destinations. Defer OCR, document replacement and deletion, long-term user profiles, streaming, reranking, new agents, a UI redesign and public multi-user hosting. An extra feature enters the 15-hour window only through an explicit scope trade.

## 3. Proposed design

```mermaid
flowchart TD
    UI[Streamlit or API client] --> API[FastAPI on loopback]
    API -->|Upload| Parse[Extract pages and split text]
    Parse --> Embed[MiniLM on CPU]
    Embed --> Store[(Qdrant)]
    Store -->|Build from all pages| Terms[BM25 in memory]
    API -->|Question and session history| Plan{Planner}
    Plan -->|Simple conversation| Direct[Label as direct]
    Plan -->|Needs live data| Web[Explain live search is unavailable]
    Plan -->|Documents| Search[Rewrite and retrieve]
    Store --> Search
    Terms --> Search
    Search --> Fuse[Rank by chunk ID and select top five]
    Fuse -->|Empty| Abstain[Insufficient evidence]
    Fuse -->|Evidence| Draft[Write with numbered citations]
    Draft --> Check{Check citations and critic verdict}
    Check -->|Pass| Answer[Answer with source cards]
    Check -->|First retry with feedback| Search
    Check -->|Fail or retry exhausted| Abstain
    Direct --> Save[Record completed turn in this session]
    Web --> Save
    Answer --> Save
    Abstain --> Save
    Save --> UI
```

**Responsibilities.** The planner selects an allowed route. The retriever rewrites a follow-up with up to three recent exchanges, retrieves dense and keyword candidates, fuses by chunk ID, and synthesizes against the best five. The critic reviews the same passages and checks support for the answer. API validation ensures that a cited number exists. A reviewer checks whether the passage actually supports the claim.

**Retry rule.** Begin with zero retries. Keep the draft private until checks pass. On the first retry, use the critic's feedback to revise the search and increment the counter when entering the second attempt. Stop after two retrieval attempts. An invalid verdict, empty evidence, explicit failure or second rejected draft returns an abstention. Never expose an unapproved draft as a fallback. Direct and unavailable routes skip the critic.

**Example UI state**

```text
Documents                      Chat                                Sources
handbook.pdf · indexed         How long can I return a purchase?   [1] handbook.pdf · p. 2
notes.md · indexed             14 days [1]                         “Returns are accepted
[Upload] [Clear chat]           Verified against documents           within 14 days …”
                               [Ask about my documents          ]
```

### Data and interface contracts

| Record | Proposed fields and lifecycle |
|---|---|
| Source document | Clean display name, normalized source key, content fingerprint and extraction version. Same name and content identify a repeat. Distinct names retain separate provenance. Treat changed content under the same name as a conflict for the MVP. |
| Chunk in Qdrant | Deterministic UUID from document identity, page, ordinal and chunking version. Store chunk text, source name, page or null, ordinal and fingerprint. Use 384-dimensional normalized vectors and cosine distance with the default MiniLM model. |
| Session | Opaque server-generated ID and the last 10 exchanges in memory. Expire idle sessions after 30 minutes. Reset deletes only that history. Restart clears histories. Persisted documents live in Qdrant. |
| Graph state | Query, mode, bounded history, route, retrieval query, context list, draft, feedback, retry count, verdict, answer and failure reason. Keep intermediate state request-local. |
| Citation | Number, chunk ID, display filename, optional page, chunk index, excerpt and fusion score. Number sources in the same order used by synthesis. Label this score as rank fusion. |
| Evaluation row | Fixture ID, expected route and source locations, observed route and cited IDs, outcome, answer support, retry count, elapsed time, model calls and error category. Use synthetic or public fixtures. |

Use a fresh collection such as `loop_documents_v2` because the existing records may lack source identity. Re-ingest from original documents. Verify dimension, counts and a known citation before switching configuration. Keep the original collection available for rollback. Serialize uploads for the single-worker demo and invalidate BM25 after writes. On partial failure report the failed upload, recover its points by deterministic ID and retry without duplicates.

| API | Proposed behavior and compatible changes |
|---|---|
| `GET /health` | Surface API, Qdrant and optional Redis status. Signal degraded operation when Qdrant is unavailable. Keep dependency errors distinct from empty search results. |
| `POST /api/v1/ingest/upload` | Multipart file, valid chunk size and overlap. Return source, chunks, points and duplicate status. Reject empty or unreadable content, oversize uploads and conflicting versions with clear errors. |
| `GET /api/v1/ingest/status` | Show the active collection, point count and availability using the selected Qdrant client. |
| `POST /api/v1/chat` | Keep `message` and optional `session_id`. Add optional `mode` with `auto` default or `documents`. Preserve the existing answer, route, verdict, sources, model and cached fields. Add `outcome` and `retry_count`. |
| `DELETE /api/v1/chat/session/{id}` | Connect the UI reset to this endpoint. Treat an expired session as already cleared in the UI. |
| `POST /api/v1/ingest/web` | Keep the route address, return an explicit disabled response in the local profile and hide its form. This is a separate feature from live query search. |

Proposed outcomes are `grounded`, `insufficient_evidence`, `direct` and `live_search_unavailable`. Preserve existing source text fields for the local evaluation script. Add page, chunk ID and citation number. Reject blank messages with 400. Use 409 for conflicting uploads, 413 for files over the proposed 10 MiB limit, 422 for unusable content, 503 for a required dependency outage and 504 for a provider timeout. The UI should show a retry action for service failures.

### Runtime and privacy

Use a loopback-only API and UI, local service port bindings and one trusted user. A session ID identifies history. Public hosting would require authentication, document ownership and access filters at retrieval time. The current generator sends prompts and selected excerpts to Groq. Use non-sensitive fixtures. Keep model access keys in an ignored local environment file. Render filenames, retrieved text and user input as data. Treat instructions inside retrieved documents as untrusted content. Log a request ID, route, status, durations and counts without raw queries, passages or credentials.

### Setup after approval

| Area | Plan |
|---|---|
| Python and UI | Use a fresh Python 3.11 environment to match the Dockerfile. Install the editable project with its development extra. Verify directly imported libraries, including the text splitter, UI dependencies and optional RAGAS adapter. Record tested versions. |
| Infrastructure | Start Qdrant with Docker Compose and retain its named volume. Redis is optional. Bind published ports to loopback. Run FastAPI and Streamlit on the host at ports 8000 and 8501. Repair the API image build separately if time permits. |
| Models | Use `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`, `EMBEDDING_DEVICE=cpu` and `EMBEDDING_DIMENSION=384`. Confirm account access for `FAST_MODEL` and `STRONG_MODEL` before the live run. The repository's two default IDs appear in the provider's enterprise list. [Groq model catalog](https://console.groq.com/docs/models) |
| Configuration | Keep `GROQ_API_KEY` local. Set `QDRANT_URL=http://127.0.0.1:6333`, `QDRANT_COLLECTION=loop_documents_v2` and leave the optional Qdrant key unset locally. Configure `REDIS_URL` only when testing Redis. Start with `CHUNK_SIZE=512`, `CHUNK_OVERLAP=64` characters and `RETRIEVAL_TOP_K=5`. |
| Local verification | From the RAG project root, start the service with `uvicorn src.api.main:app --host 127.0.0.1 --port 8000` and the UI with `streamlit run src/client/app.py --server.address 127.0.0.1`. Confirm health and an upload before running the labelled cases. |

The repository already defines most settings. The isolated collection and demo behavior above are proposed choices. [Settings](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/config/settings.py#L26-L67) · [Package dependencies](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/pyproject.toml#L1-L61) · [Embedding path](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/src/ingestion/embedder.py#L55-L81)

## 4. Work breakdown and sequence

The original estimate was 8–15 hours. Plan for **12 hours of focused work plus 3 hours of contingency** for one developer. These estimates assume the existing project is reused, one small corpus, and access to at least one suitable generation model. The first eight hours reach a functional checkpoint. Completion also requires the quality and handoff blocks. Re-estimate at the end of the first block if installation or model access prevents the live path.

| Ticket | Action after approval | Depends on | Hours | Acceptance check |
|---|---|---|---:|---|
| T1 | Establish the project root and reproduce the current startup path. | Approval | 1.0 | Record the source revision, dependency versions, install results, health response and current test baseline. Record provider availability separately. |
| T2 | Build a deterministic fixture set, fake model and API test client. | T1 | 1.0 | Health and blank-message tests make requests with assertions. Capture a failing case for evidence loss and a retry trace before fixing them. |
| T3 | Bypass the question-only response cache, isolate history and wire reset. | T2 | 1.0 | Two histories asking an identical follow-up remain separate. Reset clears one session. A new upload changes the next retrieval. Redis can be absent. |
| T4 | Fix retry accounting, parsing, route labels and fallback behavior. | T2 | 1.5 | A retry then pass makes exactly two searches with changed input. A second retry, malformed verdict or missing support cannot publish an unchecked draft. |
| T5 | Preserve document provenance and handle upload failures. | T1, T2 | 1.5 | The original filename and PDF page survive chunking. Reupload is idempotent. Invalid and oversized files fail clearly. Temporary resources are released. |
| T6 | Index and fuse by identity and paginate keyword retrieval. | T5 | 1.0 | Matching passages in separate files survive indexing. A two-page scroll fixture retrieves a last-page keyword. Dense and sparse contributions to one ID merge once. |
| T7 | Connect the evidence contract through chat and Streamlit. | T3, T4, T6 | 1.0 | A verified response has valid citation numbers and source cards. Document mode, direct answers and unavailable live search display distinct states. |
| T8 | Enforce the local demo boundary and handle outages. | T7 | 1.0 | Loopback settings, disabled URL ingestion, safe source rendering, timeouts and a degraded Qdrant case work. Logs contain no sample passages or secrets. |
| T9 | Run the labelled comparison and inspect every exception. | T7, T8 | 1.5 | Save the baseline and candidate measurements, answer rubric, miss list and latency table. Document blocked provider cases explicitly. |
| T10 | Add credential-free CI and complete a clean start from the runbook. | T9 | 1.5 | Lint and tests run in CI without live model access. A second run follows the README and reproduces the handbook demo and rollback steps. |

| Block | Suggested time | Checkpoint |
|---|---:|---|
| 1 · Baseline | 2 h | T1–T2. Record what works and reproduce failures with controlled inputs. |
| 2 · Trust the answer | 2.5 h | T3–T4. Session isolation and retry behavior pass before UI work. |
| 3 · Trace the source | 3.5 h | T5–T7. Demonstrate file → question → citation → follow-up → reset. |
| 4 · Measure | 2.5 h | T8–T9. Verify failure handling and compare retrieval quality on the same corpus. |
| 5 · Handoff | 1.5 h | T10. Rebuild from the instructions and review the evidence. |
| Reserve | Up to 3 h | Allow one hour each for environment issues, provider access and a failed quality target. Reassess scope if the reserve runs out. |

### Quality gates

**Deterministic tests.** Run the compiled LangGraph with a scripted model and controlled search results. Cover pass, retry then pass, retry twice, explicit failure, missing verdict, bad citation index, absent context, direct reply, provider timeout and live-data request. Assert call counts, final outcome and source identity. For ingestion, test duplicate filenames, identical passages across files, zero overlap, a page boundary, malformed input and failed writes. Use FastAPI lifespan fixtures so the tests exercise service wiring. Exercise the actual local Qdrant service separately.

**Evaluation set.** Retain the four starter questions and add 16 labelled cases, giving 20 total. Use 12 answerable document questions, four deliberately unsupported questions, two direct questions and two requests for current web data. Include exact terms, paraphrases and follow-ups in the document subset. Store acceptable document and page IDs plus the expected factual claim for each answerable case. The current seed has four sample passages, so add distractors until there are at least 20 searchable chunks. Otherwise a top-five retrieval test can succeed by returning every chunk. [Starter questions](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/scripts/evaluate.py#L23-L45) · [Seed passages](https://github.com/Aksharma127/LLM-in-a-loop/blob/fb574f5f8bf22a4342118a627e516e8000b15ef7/scripts/seed_data.py#L66-L108)

| Measure | Proposed threshold | How to check |
|---|---|---|
| Retrieval hit rate at five | At least 10 of 12 | Count an answerable question if its top five contain a labelled source and location. Compare dense-only and hybrid retrieval on the same corpus and disclose regressions. |
| Supported answers | At least 10 of 12 | Review all 12 against the expected claim and supporting passage. An unnecessary abstention counts as a miss. |
| Citation integrity | Every grounded answer | Every grounded answer has at least one citation, every number resolves and the cited text supports the claim. A broken or fabricated citation blocks sign-off. |
| Missing evidence and routing | 4 of 4 abstentions, 2 of 2 direct, 2 of 2 web unavailable | Check the API outcome and the matching UI label. Direct answers use no document citations. |
| Isolation, retries and failures | All deterministic cases pass | Test the same follow-up in two sessions, reset, upload after a query and the two-attempt cap. Simulate provider and database outages. |
| Latency and model use | Report the baseline and candidate | Record cold startup separately. For the 20 warm cases report median and p95 end-to-end latency, request count, model IDs, calls per question, retries and errors. Use a proposed 60-second overall chat deadline. |

Treat the thresholds as acceptance targets. Report numerator, denominator and failed examples. A 20-question corpus is a regression check for this demo. Keep live model results separate from fixture runs. Use the optional RAGAS judge for a secondary comparison only after its dependencies and provider access are verified. A failed request counts as a failure. Flag a provider-blocked report as incomplete.

### Workflow and handoff

- **Version control.** After approval, create short topic branches from the agreed baseline. Group work into session and graph fixes, ingestion and retrieval, then evaluation and docs. Each review includes the failing example, the passing test and any data migration.
- **CI and delivery.** Run Ruff and pytest against the RAG package on pull requests. Run a disposable Qdrant integration job for storage changes. Run live Groq evaluation manually with approved fixtures. The delivery target is a local demo with a versioned runbook and evaluation report.
- **Operations.** Record readiness, request duration, route, retry count and dependency error type. For an unavailable index, check the Qdrant URL, container and collection dimension. For 401 or 429 provider errors, verify model access or wait for the quota window. For stale results, verify the collection name and rebuild the keyword index. Roll back by restoring the previous application revision and collection setting together.
- **Ownership.** The project owner approves scope, supplies any required provider access through local settings and reviews the handbook demo. One implementer owns the changes, tests, measurements and setup instructions. Synthetic data and mocked calls let development proceed while live access is pending.

## 5. Approval decision

The proposed release delivers a single-user document workspace with source-linked answers, one bounded retry, explicit abstention and measurable retrieval quality. It prioritizes evidence and session correctness over additional integrations. The first approved work item is T1. Approval covers T1–T10 and the local demo scope above.
