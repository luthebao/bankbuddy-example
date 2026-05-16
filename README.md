# 🏦 BankBuddy — Multi-Agent Banking Assistant

A learning project that uses **LangChain** + **LangGraph** to build a
production-style multi-agent banking AI assistant. Built specifically to
demonstrate the patterns banks actually deploy: a supervisor that routes to
domain specialists, RAG over internal policies, tool-using ReAct loops,
SQLite-backed conversation memory, and a **human-in-the-loop** approval gate
for high-risk actions like freezing a card.

---

## Architecture

```
                    ┌─────────────────────┐
USER ──►  CLI ──►  │     SUPERVISOR      │ ─── routes ──► END
                    └─────────┬───────────┘
              ┌──────────┬────┴────┬─────────────┐
              ▼          ▼         ▼             ▼
         ┌────────┐ ┌────────┐ ┌────────┐ ┌────────────┐
         │Account │ │ Fraud  │ │  Loan  │ │ Compliance │
         │ Agent  │ │ Agent  │ │ Agent  │ │   Agent    │
         └───┬────┘ └───┬────┘ └───┬────┘ └─────┬──────┘
             │       HITL          │           RAG
        mock DB    interrupt    sim tools   FAISS+policies
             └──────────┴───────────┴────────────┘
                              ▼
                  SqliteSaver checkpoint
```

| Layer | What it shows you |
|-------|------------------|
| `state.py` | `TypedDict` graph state with the `add_messages` reducer — the canonical LangGraph chat pattern. |
| `agents/supervisor.py` | **Structured-output routing**: a `Pydantic` model forces the LLM to pick one of N specialists. No regex/JSON-parsing fragility. |
| `agents/specialists.py` | **Supervisor + workers pattern** wrapping `langgraph.prebuilt.create_react_agent` — the prebuilt ReAct loop that handles tool calls. |
| `tools/*.py` | `@tool`-decorated functions; the docstring *is* the LLM-facing API contract. |
| `rag/policy_retriever.py` | **FAISS RAG** over Markdown policies, split by header. Falls back to a deterministic hashing embedding so the demo runs without an embedding API key. |
| `graph.py` | The `StateGraph` itself: nodes, conditional edges, and `interrupt_before=["card_freeze_review"]` for HITL. |
| `cli.py` | Drives the graph with a thread-scoped `SqliteSaver`, detects interrupts via `graph.get_state(config).next`, and either resumes or denies. |

---

## Quick start

```bash
# 1. Put your API key in .env (Anthropic OR OpenAI)
cp .env.example .env
$EDITOR .env

# 2. Run the interactive chat
uv run bankbuddy
# (equivalent: uv run python main.py)

# 3. Or run the scripted 3-scenario demo
uv run python examples/demo.py
```

Everything uses **`uv`** — no `pip`, no manual venv, no `poetry`.

---

## Try these prompts

**Account inquiry** → routes to the Account agent which calls
`get_account_summary` and `list_recent_transactions`:
> "What's my balance across all accounts?"
> "Show my last 5 transactions on checking."

**Fraud detection + HITL** → routes to the Fraud agent which calls
`analyze_transactions_for_fraud`, detects the seeded suspicious cluster
(midnight RU/MT crypto charges), proposes a card freeze, and the graph
**pauses** for your approval:
> "Anything suspicious on my account? Freeze the card if so."

**Loan simulation** → routes to the Loan agent which scores you with the
underwriting policy:
> "Can I get a $30k loan over 5 years?"
> "What about $80k for 3 years?"

**Compliance + RAG** → routes to the Compliance agent which searches the
policy markdown via FAISS and answers with citations:
> "When do I need to file a SAR?"
> "What's the daily international wire limit?"
> "Do I need EDD on this customer?"

---

## LangGraph concepts demonstrated

1. **StateGraph + TypedDict state** with the `add_messages` reducer
   ([`state.py`](src/bank_buddy/state.py))
2. **Conditional edges** for routing based on a state field
   ([`graph.py`](src/bank_buddy/graph.py))
3. **Supervisor pattern** for multi-agent orchestration
   ([`agents/supervisor.py`](src/bank_buddy/agents/supervisor.py))
4. **Structured output** (Pydantic) for reliable routing decisions
5. **Prebuilt ReAct agents** (`create_react_agent`) for each specialist
6. **Tool calling** with `@tool` decorators that the LLM sees as docstring-based APIs
7. **RAG** with FAISS + `MarkdownHeaderTextSplitter`
   ([`rag/policy_retriever.py`](src/bank_buddy/rag/policy_retriever.py))
8. **Checkpointing / thread-scoped memory** via `SqliteSaver`
9. **Human-in-the-loop interrupts** via `interrupt_before=[...]` + `graph.get_state(...).next` + resuming with `stream(None, config)`
10. **State patching** via `graph.update_state(config, …)` to deny an action
11. **Streamed updates** via `stream_mode="updates"` so the CLI can render messages as they're produced

---

## Talking points

- **Why a supervisor and not a single big-prompt agent?** Smaller per-agent prompts = better tool selection, cheaper retries, isolated failure modes, and easier audit (each agent's tool calls land in one log namespace).
- **Why structured output for routing?** Banks are regulated. You need deterministic transitions, not LLM free-text you parse with a regex. `with_structured_output` is the right primitive.
- **Why HITL for the card freeze?** Anything state-changing in finance should require human approval until you've measured precision/recall in production. The `interrupt_before` pattern gives you that gate for free.
- **Why RAG over policy instead of fine-tuning?** Policies change weekly. RAG lets compliance teams update a markdown file and have the answer change immediately — no retraining, no model risk review.
- **Where would you take this next?** Add LangSmith tracing for prompt/eval observability, replace the mock DB with a real core-banking adapter, swap `SqliteSaver` for `PostgresSaver` for prod, add a guardrail agent for PII redaction, and wire the fraud agent to a real case-management system.

---

## Layout

```bash
.
├── main.py                     # `uv run python main.py` → CLI
├── pyproject.toml              # uv-managed project (Python 3.12)
├── examples/
│   └── demo.py                 # Scripted 3-scenario demo
└── src/bank_buddy/
    ├── cli.py                  # Rich-powered REPL + HITL prompt
    ├── config.py               # LLM picker (Anthropic ↔ OpenAI)
    ├── state.py                # BankingState TypedDict
    ├── graph.py                # StateGraph assembly
    ├── agents/
    │   ├── supervisor.py       # Routing brain (structured output)
    │   └── specialists.py      # Account / Fraud / Loan / Compliance ReAct agents
    ├── tools/
    │   ├── account_tools.py
    │   ├── fraud_tools.py
    │   └── loan_tools.py
    ├── rag/
    │   └── policy_retriever.py # FAISS over markdown policies
    └── data/
        ├── mock_db.py          # In-memory customers/accounts/cards/txns
        └── policies/           # Source markdown for RAG
            ├── fraud_policy.md
            ├── loan_policy.md
            ├── account_policy.md
            └── aml_policy.md
```
