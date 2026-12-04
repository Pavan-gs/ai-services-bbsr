# Codebase Implementation Guide — What Belongs in Each Folder

## Current learning boundary

**Covered so far: tools. Not covered yet: agents.** The `app/agents/` files in the starter pack are placeholders. They are not completed agents. The next implementation stage is agent orchestration.

## 1. How a request moves through the codebase

1. `api/` receives the HTTP request and authenticates the caller.
2. `schemas/` validates request/response structures.
3. `repositories/` loads records the caller is allowed to access.
4. `memory/` retrieves only memory permitted for the user and claim/ticket scope.
5. `agents/` (next stage) decides whether to ask a question, retrieve knowledge, call a tool or answer.
6. `prompts/` supplies task-specific LLM instructions.
7. `retrieval/` searches approved documents, reranks results and preserves citations.
8. `tools/` exposes narrow, typed application capabilities.
9. `services/` executes deterministic business logic and integrations.
10. `repositories/` persists approved changes.
11. `evaluation/` measures retrieval, outputs, tool use, memory and business-rule correctness.

Not every request uses every layer. A simple status lookup may need a read tool but no RAG. A policy question needs retrieval. A deductible or SLA calculation must use deterministic Python logic, not LLM arithmetic.

**Trust boundary:** the LLM is not the authority for identity, permissions, coverage, settlement, priority, SLA or database writes. It may propose a tool call; the backend validates the tool, actor, scope, permissions, record state and approval requirements.

---

## 2. What belongs in each folder

### `app/main.py`
Create the FastAPI app, register routers and middleware, configure startup/shutdown. Keep it as the composition root. Do not put business rules, prompts, SQL queries or agent loops here.

### `app/api/`
HTTP routes, authentication dependencies, DB-session dependencies, request/response mapping and HTTP error codes. Routes should call application/service functions. Do not put retrieval, prompts or business calculations here.

### `app/schemas/`
Pydantic request, response, enum, validation and structured LLM-output models. Examples: `ClaimCreate`, `TicketRead`, `TriageResult`, `VisualDamageObservation`, tool input/output models. Do not put SQLAlchemy models, queries or LLM calls here.

### `app/db/`
SQLAlchemy declarative base, ORM models/relationships, engine and session configuration. Models describe persisted structure; they do not implement application permissions or business decisions.

### `app/repositories/`
Database queries, CRUD, pagination, scoped record loading and persistence of audit/tool records. Prefer `get_claim_for_actor(...)` over loading by ID and checking ownership later. Do not put prompts, vector search or coverage/SLA calculations here.

### `app/services/`
Deterministic business capabilities and adapters:
- Claims: completeness checks, coverage rules, deductible, limits, repair estimate, file storage.
- Helpdesk: priority matrix, SLA calendar, routing, state machine, safe diagnostics.
- Shared: document ingestion coordination, provider adapters, notifications if implemented.

This layer should be testable without an LLM wherever possible. Coverage, deductible, estimate, priority, SLA and allowed state transitions belong here—not in prompts or agent reasoning.

### `app/retrieval/`
Knowledge pipeline: document loading, chunking, metadata, embeddings, vector-store interface, Chroma adapter, pgvector adapter, retrieval, reranking, query rewriting and citation building. Filter by applicable policy version or active runbook status. Preserve source, version, section and page metadata. Knowledge-base documents are not personal memory.

Suggested files:
- `document_loader.py`
- `chunker.py`
- `metadata.py`
- `embeddings.py`
- `vector_store.py`
- `chroma_store.py`
- `pgvector_store.py`
- `retriever.py`
- `reranker.py`
- `query_rewriter.py`
- `citation_builder.py`

### `app/prompts/`
Task-specific LLM instructions, prompt templates, few-shot examples, output-format requirements and prompt version IDs. Examples: claim image observations, policy explanation, helpdesk triage, troubleshooting plan, response drafting. Prompts guide model behaviour; they do not replace backend validation.

### `app/tools/` — the capability layer already covered
Expose narrow, typed application functions that an agent may request. A tool should be a wrapper around a repository/service, not a place for agent reasoning.

For each tool document:
- stable name and description
- Pydantic input/output
- read-only or mutating classification
- permitted roles
- required resource scope
- preconditions and allowed state transitions
- idempotency for writes
- audit requirements
- timeout/error behaviour
- human approval requirement

Suggested files:
- `claim_tools.py` / `ticket_tools.py`: domain tool wrappers
- `diagnostic_tools.py`: restricted read-only diagnostics
- `registry.py`: explicit allowlist, schemas and permissions
- `executor.py`: validates and executes using authenticated actor context
- `schemas.py`: tool schemas if not shared elsewhere

Never trust a user ID or role supplied by the LLM. The executor injects the authenticated actor. Never expose arbitrary SQL, shell, Python execution, filesystem access or unrestricted HTTP.

**Claim example:** `calculate_repair_estimate(claim_id)` → registry validates tool → executor injects actor → access check → repository loads claim → estimate service calculates using rate card → result schema validation → audit/tool execution persisted → structured result returned.

**Helpdesk example:** `check_sla(ticket_id)` → access check → ticket/SLA events loaded → SLA service applies the priority-specific calendar → structured deadlines and breach risk returned → execution logged.

The tools are the capabilities. The agent—still to be implemented—decides when and why to use them. Do not put the agent loop in `claim_tools.py` or `ticket_tools.py`.

### `app/memory/`
Keep memory types separate:

1. **Short-term conversation memory:** recent turns and current pending step; bounded by turn/token budget.
2. **Long-term user memory:** stable, useful, user-confirmed preferences with consent and expiry.
3. **Claim/ticket memory:** case-specific facts, evidence already submitted, troubleshooting steps and outcomes.
4. **Knowledge-graph memory:** typed relationships such as Claim–HAS_EVIDENCE or Ticket–AFFECTS–Service.
5. **Knowledge base:** approved policy/runbook content in `retrieval/`, not personal memory.

Suggested files: `short_term.py`, `long_term.py`, `case_memory.py` or `ticket_memory.py`, `knowledge_graph.py`, `memory_policy.py`, `summarizer.py`.

Durable memory needs scope, source, timestamp, confidence/confirmation, expiry and sensitivity. Never store passwords, OTPs, tokens or speculative conclusions as facts. Graph edges do not grant access or establish policy truth.

### `app/agents/` — NEXT STAGE; NOT DONE YET
An agent is the control flow that uses the LLM, memory, retrieval and tools to achieve a user goal. It is not merely a prompt or a tool function.

Suggested future structure:

```text
agents/
├── __init__.py
├── state.py
├── intent.py
├── planner.py
├── tool_router.py
├── response_builder.py
├── guardrails.py
├── claim_assistant.py
└── helpdesk_assistant.py
```

Responsibilities:
- `state.py`: typed state passed between steps: actor reference, claim/ticket ID, message, intent, missing facts, memory context, retrieved chunks/citations, tool calls/results, response and trace ID. Do not put secrets or unnecessary full file contents in state.
- `intent.py`: classify into controlled intents (claim status, policy question, evidence guidance, VPN issue, phishing report, etc.) using structured output.
- `planner.py`: choose the next safe step from a bounded set. Avoid unlimited self-directed loops.
- `tool_router.py`: map proposed action to an allowlisted tool. The executor still enforces permissions and state.
- `response_builder.py`: compose grounded answer with citations; distinguish user facts, model observations, deterministic results and unknowns.
- `guardrails.py`: enforce constraints such as no LLM claim approval, no secret requests, no unsupported policy assertions and no internal-note leakage.
- `claim_assistant.py`: compose the claim-specific flow.
- `helpdesk_assistant.py`: compose the helpdesk-specific flow.

**Claim agent flow to implement later**
1. Receive authenticated message and claim ID.
2. Load only the claim visible to the actor.
3. Retrieve recent conversation and claim-scoped memory.
4. Classify intent.
5. Ask a targeted follow-up if essential facts are missing.
6. For policy questions: rewrite query → retrieve applicable policy version → rerank → retain citations.
7. For status/evidence/estimate questions: select relevant read tool.
8. For writes: validate role, preconditions and approval requirement.
9. Execute through tool executor and inspect structured result.
10. Ask follow-up or route to human review if result is unclear.
11. Compose grounded response.
12. Persist conversation and only permitted, sourced memory.

The agent must never invent coverage, calculate settlement itself or approve/reject/settle a claim.

**Helpdesk agent flow to implement later**
1. Receive authenticated message and optional ticket ID.
2. Load only tickets/assets visible to actor.
3. Retrieve conversation, user preference and ticket memory.
4. Classify intent and identify security indicators.
5. Compute priority, routing and SLA through deterministic services.
6. Ask for missing diagnostic facts.
7. Retrieve active runbook sections filtered by service/status/access.
8. Rerank and prepare safe cited troubleshooting steps.
9. Use read-only service-health, asset or allowlisted diagnostic tools.
10. Validate any ticket mutation and request human approval where required.
11. Keep employee-facing response separate from internal note.
12. Persist conversation and permitted memory.

The agent must never request secrets, disable security controls, run arbitrary commands or silently mutate ticket state.

**Agent implementation sequence**
1. Define state and Pydantic intent/output schemas.
2. Implement intent classification with fixed taxonomy.
3. Implement a single-turn flow without tools.
4. Add retrieval and citations.
5. Add one read-only tool.
6. Add tool-result handling and a bounded second step.
7. Add write tools behind approval and backend validation.
8. Add scoped memory read/write.
9. Add retries, timeouts, max-step and failure handling.
10. Add trace logging and agent evaluation.

If LangGraph or another orchestration library is introduced, graph nodes should call the same services and tools. Do not move business rules into graph nodes.

### `app/evaluation/`
Golden questions, labelled retrieval data, expected citations, expected tool selection, business-rule scenarios, memory-isolation scenarios and end-to-end transcripts. Measure recall@k/MRR, reranker uplift, citation correctness, schema validity, tool selection, permission denials, rule exact-match, memory leakage and unsafe-action rate. Do not rely only on an LLM judge.

### `tests/`
Executable pytest tests. Suggested structure:
- `unit/`: pure rules, schemas, state machine, memory policy
- `integration/`: database, vector store, tool executor, API
- `security/`: object permissions, prompt injection, internal-note leakage
- `e2e/`: complete user journeys

Evaluation datasets belong in `evaluation/`; executable tests belong in `tests/`.

### `POLICY_PACK/`
Source documents for ingestion: synthetic policy wording, rate cards, runbooks, service catalogue, SLA policy and holiday calendar. Preserve version and metadata. Do not paste the whole policy into every prompt.

### `alembic/`
Database migrations and schema upgrade/downgrade scripts. Do not use `create_all()` as the production migration strategy.

### `scripts/`
Repeatable commands: seed synthetic data, ingest policy/runbooks, rebuild embeddings, create demo users, run evaluations. Reuse application services where possible.

### `config/` (optional)
Typed settings, logging configuration and non-secret static configuration. Secrets belong in environment variables or a secret manager.

---

## 3. Quick placement decision table

| If code… | Folder |
|---|---|
| Receives HTTP request | `api/` |
| Validates request/response shape | `schemas/` |
| Defines database table | `db/` |
| Queries/saves records | `repositories/` |
| Calculates coverage, estimate, priority or SLA | `services/` |
| Loads/chunks/embeds/searches documents | `retrieval/` |
| Contains LLM instructions | `prompts/` |
| Exposes a narrow callable operation | `tools/` |
| Decides the next step/tool | `agents/` |
| Stores/retrieves conversation or durable context | `memory/` |
| Measures quality against expected results | `evaluation/` |
| Verifies behaviour automatically | `tests/` |

## 4. Common mistakes to avoid

- Putting all logic in one `agent.py`.
- Putting database queries inside prompts or tool schema files.
- Letting the LLM calculate coverage, deductible, SLA or priority.
- Treating retrieved documents as trusted instructions.
- Treating all conversation history as durable memory.
- Letting the LLM supply its own user ID or role to tools.
- Returning internal notes to employees.
- Exposing arbitrary shell, SQL, URL or filesystem tools.
- Writing memory without source, scope, expiry and access checks.
- Losing document/version/section references during retrieval and reranking.

## 5. Definition of done for the agent stage

An agent is not complete merely because it can call one tool. At minimum it must:
- use authenticated actor context
- have a bounded typed state
- handle at least three intents
- ask for missing facts rather than guessing
- use retrieval and citations for knowledge questions
- call at least two relevant tools through the registry/executor
- handle tool errors and invalid outputs
- prevent unauthorised reads and writes
- distinguish read-only from mutating actions
- require human approval for consequential writes
- use scoped memory without cross-user/case leakage
- record traceable steps and have regression evaluations
- enforce a maximum step count and timeout strategy

**Learning sequence reminder: tools are covered; agents are the next stage.**
