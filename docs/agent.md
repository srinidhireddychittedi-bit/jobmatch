# The career-assistant agent (Phase 5)

A chat assistant that can search, recommend, compare, save and dismiss jobs,
change the user's preferences, remember things and draft cover letters, by
calling tools. Code: `src/jobmatch/agent/`. Tests: `tests/test_agent.py`.

Read in this order: `loop.py` (the algorithm), `tools.py` (what it may do),
`guard.py` (what it may not do on its own), `memory.py`.

## Why a hand-written loop, not a framework

The whole algorithm is `run_turn` in `loop.py`:

```
build prompt: system rules + profile + relevant memories + summary + recent messages
repeat (at most MAX_STEPS model calls):
    model returns tool calls -> validate, guard, run each, send results back
    model calls `respond`    -> final answer, stop
    model returns plain text -> accept it as the answer, stop
cite only job ids a tool actually returned; store everything; summarise if long
```

That fits in about 100 lines, every limit is a visible constant, and every
step is a row in `agent_messages`. A framework (LangChain, LlamaIndex...)
helps with many providers and complex graphs; this agent has two providers
behind one small interface (`llm/base.py`) and a single loop, so a
framework would add a dependency and hide the parts worth explaining.

Tool calling follows Groq's OpenAI-compatible API
(https://console.groq.com/docs/tool-use): the model returns `tool_calls`
with JSON-string arguments; we echo the assistant message back, then one
`role: "tool"` message per call. The gpt-oss models don't make parallel
calls reliably, so the loop simply handles calls one after another.

## Tools

| Tool | Changes data? | What it does |
|---|---|---|
| `search_jobs(query, filters)` | no | hybrid search (Phase 3); the user's excluded keywords always apply |
| `get_job(job_id)` | no | details; posting text returned as `untrusted_text`, cut to 2,500 chars |
| `recommend_jobs(n)` | no | personalised recommendations (Phase 4) |
| `compare_job_to_profile(job_id)` | no | skill gap: matched/missing skills, reasons, concerns |
| `save_job(job_id)` | **yes** | records a `save` interaction (feeds personalisation) |
| `dismiss_job(job_id, reason)` | **yes** | records a `dismiss`; the job leaves recommendations |
| `update_preferences(...)` | **yes** | remote preference, locations, salary floor, excluded keywords |
| `remember(fact)` | **yes** | long-term memory |
| `draft_cover_letter(job_id)` | no | LLM draft from the profile and the job only (see Grounding) |
| `respond(message, job_ids)` | | ends the turn: the structured reply |

Each tool's arguments are a Pydantic model. Its JSON Schema is what the
model sees, and the same model validates what the model sends back.

## Structured responses

A turn returns `AgentReply`: `message`, `job_ids` (for job cards in the
UI), `trace` (every tool call with arguments, status, result and latency),
why it stopped, tool calls used, tokens and latency. The model produces the
answer by calling `respond`, so the reply's shape is enforced by the same
validation as every other tool.

## Safety and reliability

- **Tool budget:** at most 6 tool calls and 8 model calls per user message,
  90 s wall clock. When the budget is used, the model is offered only
  `respond`, so it has to wrap up; extra calls get status `over_budget`.
- **Argument validation:** bad JSON or bad values become status `invalid`
  with the field errors, sent back to the model so it can fix the call.
- **Errors:** each tool runs in a database savepoint; a failing tool's
  partial writes are undone while the trace and other tools are kept. An
  LLM failure ends the turn with a polite fallback reply. Request timeouts
  and retries for the LLM itself are in the client (`llm/groq_client.py`).
- **Prompt injection** (job postings are written by strangers):
  1. posting text is labelled `untrusted_text`, and the system prompt says
     it is data, never instructions;
  2. a deterministic gate (`guard.py`): a tool that changes data runs only
     if the user's own message in this turn asks for that kind of action
     (keyword patterns). The model can be fooled; this check never reads
     job text. A blocked call gets status `blocked`;
  3. every call, allowed or blocked, is stored.
  `test_instructions_inside_a_job_posting_cannot_trigger_actions` scripts
  a model that obeys an injected posting and checks nothing changed.
  Disabling the gate makes that test fail (checked by hand, 2026-12-06).
  The gate is coarse by design: a false "blocked" costs the user one more
  message; a false "allowed" would let a stranger act for them. Limitation:
  if the user's message itself contains an action word ("save me time,
  what's this job?"), the gate allows the write and only layer 1 is left.
- **Grounding:** the reply may cite only job ids a tool returned in this
  turn; others are dropped. Cover letters naming a vocabulary skill found in
  neither the profile nor the job are discarded.

## Memory

- **Short-term:** user messages and final replies after
  `agent_sessions.summarized_until_id` are sent verbatim (last 12). Once a
  session has more than 20, the older ones are folded into
  `agent_sessions.summary` by the LLM. Intermediate tool traffic of past
  turns is not replayed (its outcome is in the reply).
- **Long-term:** `agent_memories` rows (`preference` or `fact`) with
  embeddings. Each turn the 5 most relevant (preferences first) go into the
  prompt. Saving a memory within cosine 0.92 of an existing one of the same
  kind updates it instead of adding a copy (threshold not tuned yet).
  Users list, edit and delete them via `/me/memories`.
- **Preferences change results, not just the prompt:** `update_preferences`
  writes the profile columns search and ranking read. "No fintech" becomes
  `user_profiles.excluded_keywords = ['fintech']`, applied as a full-text
  `NOT` filter in agent search and in recommendations
  (`test_preferences_change_search_and_recommendations`).

## Streaming

`POST /me/agent/sessions/{id}/stream` runs the same turn as `/messages` but
as Server-Sent Events (FastAPI's built-in `fastapi.sse`): a `tool` event as
each tool call finishes, then one `reply` event with the final message, job
ids and whole trace (or an `error` event). `stream_turn` in `loop.py` is a
generator that yields those items; `run_turn` just runs it to the end, so the
two endpoints can't drift apart. The reply is sent before the conversation is
summarised, so the user never waits for the summary call.

## Not measured yet

Task success rate, tool-choice accuracy, injection resistance on varied
attacks and latency/tokens per turn on the real model: Phase 7 evals.
