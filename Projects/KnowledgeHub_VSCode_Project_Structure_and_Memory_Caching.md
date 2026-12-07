# KnowledgeHub — VS Code Project Structure

This is the common repository structure for the nine-day incremental project. Create folders progressively as each component is introduced; do not create empty folders just to match the tree.

```text
KnowledgeHub/
│
├── .env
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── pyproject.toml                  # Optional: tooling and package configuration
│
├── data/
│   ├── raw/
│   │   ├── policies/               # 6 policy PDFs/TXT files
│   │   ├── sops/                   # 5 SOP PDFs/TXT files
│   │   └── historical_claims/      # 8 historical case PDFs/TXT files
│   │
│   ├── synthetic_db/
│   │   ├── claims.json
│   │   ├── policies.json
│   │   ├── rate_card.json
│   │   └── coverage_rules.json
│   │
│   ├── evaluation/
│   │   ├── rag_golden_questions.json
│   │   └── tool_test_cases.json
│   │
│   └── agent_scenarios/
│       └── claim_workflow_scenarios.json
│
├── storage/
│   ├── chroma_db/                  # Persistent ChromaDB files; normally gitignored
│   ├── cache/                      # Optional local cache persistence for development
│   ├── checkpoints/                # Local LangGraph checkpoint storage if file-based
│   └── application.db              # SQLite for claims/reviews/audit if selected
│
├── notebooks/
│   ├── 01_document_loading.ipynb
│   ├── 02_chunking_experiments.ipynb
│   ├── 03_embeddings_and_chroma.ipynb
│   ├── 04_dense_sparse_hybrid_rag.ipynb
│   ├── 05_reranking_and_evaluation.ipynb
│   └── 06_memory_and_cache_experiments.ipynb
│
├── src/
│   └── knowledgehub/
│       ├── __init__.py
│       │
│       ├── config/
│       │   ├── settings.py         # Environment settings, model IDs, paths
│       │   └── logging_config.py
│       │
│       ├── schemas/
│       │   ├── documents.py        # Pydantic document/API schemas
│       │   ├── claims.py           # Claim and policy schemas
│       │   ├── tools.py            # Tool input/output schemas
│       │   ├── assessment.py       # Preliminary assessment schema
│       │   └── review.py           # Human review schema
│       │
│       ├── ingestion/
│       │   ├── loaders.py          # PDF/TXT loading
│       │   ├── normalizer.py       # Text cleanup
│       │   ├── metadata.py         # Metadata extraction and validation
│       │   ├── chunking.py         # Recursive/selected chunking
│       │   └── indexer.py          # Gemini embeddings + Chroma persistence
│       │
│       ├── retrieval/
│       │   ├── dense.py            # ChromaDB vector retrieval
│       │   ├── lexical.py          # BM25 retrieval
│       │   ├── fusion.py           # Reciprocal Rank Fusion
│       │   ├── reranker.py         # Cross-encoder reranking
│       │   ├── filters.py          # Metadata and access filters
│       │   └── retriever.py        # Unified retrieval interface
│       │
│       ├── rag/
│       │   ├── prompts.py
│       │   ├── query_rewriter.py
│       │   ├── chain.py
│       │   ├── answer_generator.py
│       │   └── citations.py
│       │
│       ├── tools/
│       │   ├── claims.py           # get_claim_details
│       │   ├── policy.py           # lookup_policy_coverage
│       │   ├── estimates.py        # calculate_repair_estimate
│       │   └── knowledge.py        # search_knowledge
│       │
│       ├── agents/
│       │   ├── gemini_tool_agent.py
│       │   ├── policy_specialist.py
│       │   ├── evidence_specialist.py
│       │   └── assessment_coordinator.py
│       │
│       ├── workflows/
│       │   ├── state.py            # Typed LangGraph state
│       │   ├── nodes.py            # Graph node functions
│       │   ├── routing.py          # Conditional routing
│       │   ├── claim_graph.py      # Graph construction/compilation
│       │   └── review_flow.py      # Pause/resume review flow
│       │
│       ├── memory/
│       │   ├── conversation.py     # Per-session conversation history
│       │   ├── summarizer.py       # Summarise long conversations
│       │   ├── session_store.py    # Session persistence and isolation
│       │   └── case_context.py     # Persisted claim/case context
│       │
│       ├── cache/
│       │   ├── keys.py             # Cache key construction
│       │   ├── embedding_cache.py  # Cache query embeddings
│       │   ├── retrieval_cache.py  # Cache retrieval results
│       │   └── response_cache.py   # Cache eligible final responses
│       │
│       ├── mcp/
│       │   ├── server.py
│       │   └── client.py
│       │
│       ├── services/
│       │   ├── claim_service.py    # Shared application/business services
│       │   ├── knowledge_service.py
│       │   └── review_service.py
│       │
│       ├── repositories/
│       │   ├── claims_repository.py
│       │   ├── policies_repository.py
│       │   ├── review_repository.py
│       │   └── audit_repository.py
│       │
│       ├── observability/
│       │   ├── audit.py
│       │   ├── tracing.py
│       │   └── progress_events.py
│       │
│       └── api/
│           ├── main.py
│           ├── dependencies.py
│           └── routes/
│               ├── documents.py
│               ├── knowledge.py
│               ├── claims.py
│               ├── reviews.py
│               └── audit.py
│
├── tests/
│   ├── unit/
│   │   ├── test_tools.py
│   │   ├── test_chunking.py
│   │   ├── test_filters.py
│   │   ├── test_memory.py
│   │   └── test_cache.py
│   ├── integration/
│   │   ├── test_chroma_retrieval.py
│   │   ├── test_rag_api.py
│   │   ├── test_claim_graph.py
│   │   ├── test_human_review.py
│   │   └── test_mcp.py
│   └── evaluation/
│       ├── evaluate_retrieval.py
│       └── evaluate_answers.py
│
├── scripts/
│   ├── ingest_all.py
│   ├── rebuild_chroma.py
│   └── seed_synthetic_database.py
│
└── Dockerfile
```

## Memory: what to implement

Memory is not one single database or one global conversation transcript. Implement three distinct forms:

1. **Conversation memory:** retain recent messages for one `session_id`, so follow-up questions such as “What about theft?” can be understood.
2. **Conversation summary memory:** when a session becomes long, summarise older turns and retain the useful context rather than sending the entire transcript on every request.
3. **Case/workflow memory:** persist claim assessment state, reviewer decisions and case history against the `claim_id`. LangGraph checkpointing supports resuming an interrupted workflow; the business case record and audit history should also be persisted separately.

Rules:
- Session A must never see Session B's conversation.
- Do not treat conversation memory as the authoritative source for claim or policy facts.
- Fetch current claim/policy facts from structured repositories/tools.
- Store only the context needed for the task and apply retention/access controls.
- LangGraph state is the state of one execution; it is not automatically the same as long-term memory.

## Caching: what to implement

Implement three cache types as the project progresses:

1. **Query embedding cache (Day 33/34):** cache an embedding for an identical normalised query and embedding-model version. This avoids repeating the embedding API call.
2. **Retrieval cache (Day 34):** cache ranked chunk IDs/results for an identical query, filter set, collection/index version and retrieval configuration.
3. **Response cache (Day 39):** optional and tightly controlled. Cache only responses that are safe to reuse. Do not cache claim-specific answers across users or cases.

Cache key requirements:
- Include model/version and relevant prompt/index version where appropriate.
- Include tenant/user/role and access-filter identity for protected retrieval.
- Include claim ID and current record version for claim-specific data, or do not cache it.
- Never allow a cached result to bypass a permission check.
- Define TTL, invalidation and maximum size.
- For this project, an in-process TTL cache is acceptable initially. A Redis backend can be an extension if Redis is in the curriculum, but Redis is not required for this nine-day deliverable.

## Where each concept appears in the nine days

| Day | Memory | Caching |
|---|---|---|
| 32 | — | — |
| 33 | — | Query embedding cache can be introduced |
| 34 | Conversation history, query contextualisation and session isolation | Retrieval cache |
| 35 | Conversation context passed into tool calling | Reuse embedding cache |
| 36 | LangGraph execution state and checkpoint | Cache stable knowledge retrieval only |
| 37 | Conversation summary and persisted case context; distinguish state vs memory | Cache must not interfere with reviewer decisions |
| 38 | MCP session context is separate from business memory | Respect permissions in MCP-backed retrieval cache |
| 39 | Preserve context across retry/resume | TTL, invalidation, response-cache safety |
| 40 | Test memory isolation and workflow recovery | Test cache hits, misses, expiry and invalidation |

## Suggested implementation order

- Days 32–33: keep the core RAG pipeline simple; optionally add query embedding cache after the baseline works.
- Day 34: add session-scoped conversation history and retrieval cache.
- Day 36: add LangGraph state and checkpointing.
- Day 37: add summary memory and persisted case context; test isolation.
- Day 39: add cache expiry/invalidation and evaluate safe response caching.
- Day 40: run tests for memory isolation, stale cache prevention and permission-aware cache keys.

## Git hygiene

Example `.gitignore` entries:
```gitignore
.env
__pycache__/
.pytest_cache/
.ipynb_checkpoints/
storage/chroma_db/
storage/cache/
storage/checkpoints/
*.db
```
Commit the synthetic source documents and JSON fixtures. Do not commit API keys, real customer data, local cache files or generated vector database files unless the project lead explicitly requests a reproducible index snapshot.
