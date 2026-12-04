# Customer Feedback Classifier

Reads customer feedback for an online store and labels each message with:

- **Sentiment:** positive, negative or neutral
- **Category:** delivery, bug report, usability, feature request, pricing, customer service, product quality or general
- **Urgency:** high, medium or low

Messages that need action also get a short summary and next steps. A priority table then shows which category to fix first.

**Live demo:** https://customer-feedback-classifier.streamlit.app/

## How it works

1. Jev, TypeSafe's decision model, picks all three labels in one request and returns a probability for each.
2. If any label has a probability below 0.6, an LLM (`gpt-oss-20b` on Groq) gives a second opinion on that label.
3. If the message is negative, or its urgency is medium or high, the LLM writes a summary and action items.
4. Results are saved in SQLite.

The priority score is calculated in code: urgency (high 3, medium 2, low 1) multiplied by negativity (negative 1, neutral 0.3, positive 0), added up for each category.

## Built with

LangGraph, LangChain, Jev (TypeSafe), Groq, FastAPI, SQLite, pandas and Streamlit.

## Evaluation

The test set (`data/gold.jsonl`) has 132 hand-labelled messages.

| | Jev + LLM second opinion (used by the app) | Jev only | LLM only |
|---|---|---|---|
| Sentiment accuracy | 96.2% | 96.2% | 84.8% |
| Category accuracy | 97.7% | 97.0% | 92.4% |
| Urgency accuracy | 98.5% | 98.5% | 79.5% |
| All three correct | 92.4% | 91.7% | 66.7% |
| Cost per 1,000 messages | $0.044 | $0.039 | $0.070 |

- The second opinion was needed for 7.6% of messages.
- Average time per message was 395 ms for Jev and 2.7 s for the LLM.
- The 0.6 limit was chosen after comparing 0.5 to 0.9. All the numbers are in `data/eval_report.json`.

## Run it

Needs Python 3.13, [uv](https://docs.astral.sh/uv/), a Groq API key and a TypeSafe API key.

Create a `.env` file:

```
GROQ_API_KEY=
TYPESAFE_API_KEY=
```

Then:

```bash
uv sync
uv run streamlit run app.py     # dashboard
uv run uvicorn main:app         # API, documentation at /docs
```

To run the evaluation:

```bash
uv run python evaluate.py
```

The evaluation script can also compare a third labeller, ScaleDown, so it expects `SCALEDOWN_API_KEY` in `.env` as well.

## API

| Request | What it does |
|---|---|
| `POST /classify` | Labels one message |
| `POST /classify/csv` | Labels a CSV file with a `feedback`, `text` or `review` column |
| `GET /stats` | Counts by sentiment, category and urgency |
| `GET /priorities` | Categories ranked by priority |
| `GET /priorities.csv` | The same table as a CSV file |
| `GET /insights` | A short written report for the product team |

## Files

| File | What it does |
|---|---|
| `classify.py` | Labels, thresholds and the LangGraph workflow |
| `store.py` | Saves and reads results |
| `insights.py` | Priority table and report |
| `main.py` | FastAPI service |
| `app.py` | Streamlit dashboard |
| `evaluate.py` | Runs the test set |
