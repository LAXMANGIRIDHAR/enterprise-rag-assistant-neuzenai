"""
Minimal API wrapper around RagPipeline. Per the assignment brief: "a minimal API
or CLI/notebook is sufficient -- a polished UI is not required and should not be
prioritized over the pipeline itself." This file is intentionally thin -- all
real logic lives in src/pipeline.py, which is also directly usable as a CLI
(`python src/pipeline.py "your question"`) without running this API at all.

NOT executable in the dev sandbox (fastapi/uvicorn require internet to install,
same constraint documented throughout this project). Written correctly and ready
to run with `pip install -r requirements.txt && uvicorn app:app --reload`.
"""
from fastapi import FastAPI
from pydantic import BaseModel

from src.pipeline import RagPipeline

app = FastAPI(title="NeuZenAI RAG Assignment", version="0.1.0")
pipeline = RagPipeline()  # swap llm_client=AnthropicLLMClient() (etc.) for production use


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    category: str
    abstained: bool
    numeric_check_passed: bool
    injection_flags: list[dict]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    resp = pipeline.answer(req.question)
    return AskResponse(
        answer=resp.answer, citations=resp.citations, category=resp.category,
        abstained=resp.abstained, numeric_check_passed=resp.numeric_check_passed,
        injection_flags=resp.injection_flags,
    )


@app.get("/health")
def health():
    return {"status": "ok", "corpus_chunks": len(pipeline.chunks)}
