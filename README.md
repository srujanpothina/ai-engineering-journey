# ai-engineering-journey
My AI engineer journey from gound 0
# AI Engineering Journey

A hands-on portfolio documenting my transition from backend engineering
to applied AI engineering.

## Week 1: Python service foundations

The initial service demonstrates:

- A `src`-based Python package
- FastAPI routing
- Pydantic response validation
- Generated OpenAPI documentation
- Automated API testing with pytest

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Run locally

```bash
python -m uvicorn ai_service.main:app --reload
```

## Quality checks

```bash
python -m pytest -q
python -m ruff check .
python -m mypy
```

## Classifier design

The `/classify` endpoint validates incoming text and delegates classification
to a `ClassificationProvider`. The rule-based provider gives us a repeatable
baseline. A model-backed provider can use the same interface and response
schema, and a stub provider lets API tests run without a model or network.
The rule provider's fixed confidence scores are heuristic values.

## Week 2 classifier experiment

Compare the rules with a learned classifier on the same synthetic support
tickets. See the [results and rerun instructions](experiments/README.md).
