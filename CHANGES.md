# NeuZenAI RAG — Ollama conversion

These are the final changed files for running the application with a local Ollama LLM instead of TemplateLLMClient.

## Active LLM
- Provider: `ollama`
- Model: `qwen3:4b`
- Host: `http://127.0.0.1:11434`
- Temperature: `0`
- No Gemini/OpenAI/Anthropic API key is required for the active path.

## TemplateLLMClient
`TemplateLLMClient` is retained inside `src/generation.py` only for deterministic tests/evaluation compatibility. It is not selected by `config.yaml` and is not used by the normal application pipeline.

## Run without conda
```bash
cd "/Users/laxmangiridharravada/Desktop/files (3)/neuzenai-rag"
python3 -m pip install -r requirements.txt
ollama pull qwen3:4b
python3 -m streamlit run streamlit_app.py
```

API mode:
```bash
python3 -m uvicorn app:app --reload
```

The Ollama service must be running locally. If `ollama run qwen3:4b` works in another terminal, the model is available.
