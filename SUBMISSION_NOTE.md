# Submission Note

## NeuZenAI AI Engineer — RAG Technical Assignment

This submission contains the complete RAG pipeline, evaluation harness, tests,
architecture documentation, architecture diagram, and reproducible setup
instructions.

### Important implementation note

The default configuration uses `TemplateLLMClient` as a deterministic offline
stand-in because the original development environment did not provide usable
LLM API access. `TemplateLLMClient` is explicitly **not a real LLM** and is not
presented as production-quality natural-language generation.

The generation layer also contains production-ready `OpenAILLMClient` and
`AnthropicLLMClient` implementations behind the same `LLMClient` interface.
The provider can be selected through `config.yaml` / environment configuration
without changing the rest of the RAG pipeline.

The evaluation report deliberately separates what was validated in the sandbox
from what requires a real embedding model, reranker, or LLM.

### Main deliverables

- `README.md` — setup, architecture summary, trade-offs, evaluation commands
- `ARCHITECTURE.md` — detailed architecture decisions and alternatives
- `architecture_diagram.png` — ingestion → retrieval → generation flow
- `EVALUATION_REPORT.md` — metrics, methodology, and five concrete failure cases
- `src/` — ingestion, retrieval, routing, generation, and guardrails
- `evaluation/` — retrieval and generation evaluation harnesses
- `tests/` — automated tests
- `.git/` — incremental Git history

### Evaluation commands

```bash
python evaluation/retrieval_eval.py
python evaluation/generation_eval.py
pytest tests/
```

### Run the application

```bash
streamlit run streamlit_app.py
```

The default configuration is intentionally sandbox/offline-safe. For production
validation, configure a real embedding model and a real LLM provider as
described in `README.md` and `config.yaml`.


## Local LLM
The application generation provider is configured for Ollama in `config.yaml` and uses the local `qwen3:4b` model. `TemplateLLMClient` remains available only for deterministic test/evaluation use.
