# Scenario 02 — Autonomous Customer Support Triage Agent

## Overview

This scenario implements a compact multi-agent customer support pipeline that classifies a ticket, retrieves local context from mock account/order/FAQ data, drafts a reply, and decides whether the ticket should be sent or escalated.

The implementation is fully self-contained and does not require any proprietary API keys. By default it runs with deterministic local logic, and it can optionally use a local open-source model through Ollama.



## Architecture

Agents and handoff flow:

```text
Ticket -> Classifier Agent -> Resolver Agent -> Drafter Agent -> Escalation Decider -> JSON + Markdown output
```

### Agent roles

- **Classifier Agent**
  - Detects the primary intent.
  - Flags ambiguous or abusive tickets.
  - Assigns urgency, sentiment, and confidence.

- **Resolver Agent**
  - Uses the mock tools.
  - Looks up account data, order data, and FAQ matches.
  - Returns bounded context only; no invented facts.

- **Response Drafter Agent**
  - Writes the customer-facing reply.
  - Keeps the response short, calm, and specific.
  - Adjusts tone for abuse or missing context.

- **Escalation Decider Agent**
  - Applies a principled rule.
  - Sends only low-risk, well-grounded tickets.
  - Escalates abuse, ambiguity, policy-sensitive billing issues, and missing context.

## Prompt design rationale

Each agent has a narrow prompt and a narrow job:

- the classification prompt focuses on intent and risk only
- the resolver prompt focuses on safe context gathering
- the drafter prompt focuses on phrasing and user experience
- the escalation prompt focuses on the final SEND vs ESCALATE decision

The prompts are strict about JSON-only output. That makes the pipeline easy to parse, and easy to modify one stage at a time.


## Framework and model choices

The baseline orchestration is intentionally lightweight so the logic stays easy to read in one day.

For the model layer, the repo supports a fully open-source local setup through **Ollama**. That means no OpenAI key, no external SaaS dependency, and no need to send assessment data to a third-party API.


Model used

- OLLAMA_MODEL=phi3:mini - Faster 


## Streamlit UI

`streamlit_app.py` provides:

- a single-ticket preview
- a run-all button
- download buttons for JSON and markdown output
- a side panel with counts for tickets, accounts, orders, and FAQ entries
- a architecture walkthrough mode toggle for the walkthrough

## Mock data

Included under `data/`:

- `tickets.json` — 12 diverse support tickets
- `accounts.json` — mock customer records
- `orders.json` — mock billing/order data
- `faq.json` — mock knowledge-base entries

The ticket set includes billing, refund, bug, feature request, account access, ambiguous, and abusive examples.

## Output format

Each run writes:

- `outputs/sample_run.json` — structured parseable output
- `outputs/sample_report.md` — readable report for review

Each ticket record includes:

- classification fields
- tool resolution fields
- draft reply
- SEND / ESCALATE decision
- confidence and no-context flags

## Known limitations

- The tool retrieval is intentionally simple and keyword-driven.
- The deterministic fallback is not a true LLM; it is there to keep the demo runnable everywhere.
- Billing disputes that need policy judgment still escalate rather than guessing.
- The mock FAQ search can return broad matches if the ticket wording is very generic.
- The framework-free orchestration wrapper is presentation-friendly and keeps the core logic deterministic.

## How to run


### Open-source local model mode with Ollama

1. Start Ollama locally.
2. Pull a model, for example:

```bash
ollama pull phi3:mini
```

3. Set the environment variables:

```bash
export LLM_PROVIDER=ollama
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=phi3:mini
```

4. Run the pipeline:

```bash
cd Code
python main.py
```

### Streamlit UI

```bash
streamlit run Code/streamlit_app.py
```

