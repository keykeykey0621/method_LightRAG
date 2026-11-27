import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.core import build_rag, generate_answer_with_config, retrieve


rag = build_rag()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await rag.initialize_storages()
    yield
    await rag.finalize_storages()


app = FastAPI(title="method_LightRAG Retrieval", lifespan=lifespan)


class LLMConfig(BaseModel):
    model: str = Field(min_length=1)
    api_base: str = Field(min_length=1)
    api_key: str = Field(min_length=1)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    generate_answer: bool = False
    llm_config: LLMConfig | None = None
    mode: str = "mix"


@app.get("/health")
async def health():
    return {"status": "ok", "method": "method_LightRAG"}


@app.post("/query")
async def query(request: QueryRequest):
    query_text = request.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="query must not be blank")
    if request.mode not in {"local", "global", "hybrid", "naive", "mix"}:
        raise HTTPException(status_code=400, detail="invalid mode")
    if request.generate_answer and request.llm_config is None:
        raise HTTPException(
            status_code=400,
            detail="llm_config is required when generate_answer=true",
        )
    started = time.perf_counter()
    context = await retrieve(rag, query_text, request.mode)
    answer = None
    if request.generate_answer:
        config = request.llm_config
        assert config is not None
        answer = await generate_answer_with_config(
            query_text,
            context,
            model=config.model,
            api_base=config.api_base,
            api_key=config.api_key,
        )
    response = {
        "context": context,
        "key_nodes": [],
        "nodes": [],
        "edges": [],
        "chunks": [],
        "kg_id": "method-LightRAG",
        "trace_id": str(uuid.uuid4()),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    if answer is not None:
        response["answer"] = answer
    return response

