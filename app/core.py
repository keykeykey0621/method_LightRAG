from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc


ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path(
    os.getenv("LIGHTRAG_STORAGE_DIR", str(ROOT / "storage"))
).expanduser()
MODEL_CACHE = Path(
    os.getenv("EMBEDDING_MODEL_CACHE", str(ROOT / "models" / "huggingface"))
).expanduser()
LOGGER = logging.getLogger(__name__)

_device_queue: asyncio.Queue[str] | None = None
_embedding_cache: OrderedDict[bytes, bytes] = OrderedDict()
_embedding_cache_lock = threading.Lock()
_embedding_cache_hits = 0
_embedding_cache_misses = 0
_embedding_device_calls: dict[str, int] = {}
_llm_rate_lock: asyncio.Lock | None = None
_llm_last_request = 0.0
_llm_cooldown_until = 0.0


def _configure_nano_vectordb_load() -> None:
    """Avoid an unnecessary full-matrix normalization during trusted reloads.

    NanoVectorDB normalizes every vector before each cosine upsert, then saves
    that already-normalized matrix.  Its default loader normalizes the entire
    matrix again, which is mathematically redundant and becomes very costly
    for the full method_LightRAG index.  This opt-in patch affects loading only;
    future upserts retain NanoVectorDB's ordinary normalization path.
    """
    if os.getenv("NANO_VDB_SKIP_LOAD_RENORMALIZE", "0") != "1":
        return
    from nano_vectordb import NanoVectorDB

    if getattr(NanoVectorDB, "_lightrag_plus_fast_load", False):
        return

    def _trusted_pre_process(self) -> None:
        # ``load_storage`` may expose the decoded matrix through a read-only
        # buffer.  Normal NanoVectorDB preprocessing replaces it with a new,
        # writable normalized array.  Keep that mutability guarantee while
        # avoiding the redundant O(n*d) normalization pass.
        storage = self._NanoVectorDB__storage
        storage["matrix"] = np.array(storage["matrix"], dtype=np.float32, copy=True)
        LOGGER.info(
            "Skipping redundant NanoVectorDB load-time renormalization; "
            "materialized writable matrix for %s",
            self.storage_file,
        )

    NanoVectorDB.pre_process = _trusted_pre_process
    NanoVectorDB._lightrag_plus_fast_load = True


def _api_key() -> str:
    value = os.getenv("OPENAI_API_KEY", "").strip()
    if value:
        return value
    for path in (ROOT / "API_key.txt",):
        if path.exists():
            match = re.search(r"sk-[A-Za-z0-9_-]+", path.read_text(encoding="utf-8-sig"))
            if match:
                return match.group(0)
    raise RuntimeError("OPENAI_API_KEY is not configured")


def embedding_devices() -> tuple[str, ...]:
    raw = os.getenv("EMBEDDING_DEVICES", os.getenv("EMBEDDING_DEVICE", "cuda"))
    devices = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not devices:
        raise RuntimeError("EMBEDDING_DEVICES must contain at least one device")
    return devices


@lru_cache(maxsize=None)
def embedding_model(device: str) -> SentenceTransformer:
    return SentenceTransformer(
        os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        device=device,
        cache_folder=str(MODEL_CACHE),
        trust_remote_code=True,
    )


def _cache_key(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _lookup_cached_embeddings(texts: list[str]) -> tuple[list[np.ndarray | None], list[int]]:
    global _embedding_cache_hits, _embedding_cache_misses
    resolved: list[np.ndarray | None] = [None] * len(texts)
    missing: list[int] = []
    if int(os.getenv("EMBEDDING_CACHE_MAX_ITEMS", "800000")) <= 0:
        return resolved, list(range(len(texts)))
    with _embedding_cache_lock:
        for index, text in enumerate(texts):
            key = _cache_key(text)
            payload = _embedding_cache.get(key)
            if payload is None:
                missing.append(index)
                _embedding_cache_misses += 1
            else:
                _embedding_cache.move_to_end(key)
                resolved[index] = np.frombuffer(payload, dtype=np.float32)
                _embedding_cache_hits += 1
    return resolved, missing


def _store_cached_embeddings(texts: list[str], vectors: np.ndarray) -> None:
    capacity = int(os.getenv("EMBEDDING_CACHE_MAX_ITEMS", "800000"))
    if capacity <= 0:
        return
    with _embedding_cache_lock:
        for text, vector in zip(texts, vectors):
            key = _cache_key(text)
            _embedding_cache[key] = np.asarray(vector, dtype=np.float32).tobytes()
            _embedding_cache.move_to_end(key)
        while len(_embedding_cache) > capacity:
            _embedding_cache.popitem(last=False)


def embedding_cache_stats() -> dict[str, int]:
    with _embedding_cache_lock:
        stats = {
            "items": len(_embedding_cache),
            "hits": _embedding_cache_hits,
            "misses": _embedding_cache_misses,
        }
        stats.update(
            {f"device_calls[{device}]": count for device, count in _embedding_device_calls.items()}
        )
        return stats


def _encode_on_device(device: str, texts: list[str]) -> np.ndarray:
    with _embedding_cache_lock:
        _embedding_device_calls[device] = _embedding_device_calls.get(device, 0) + 1
    LOGGER.info("Encoding %d texts on %s", len(texts), device)
    model = embedding_model(device)
    result = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "12")),
        show_progress_bar=False,
    )
    return np.asarray(result, dtype=np.float32)


async def embed_texts(texts: list[str]) -> np.ndarray:
    global _device_queue
    if not texts:
        return np.empty((0, 1024), dtype=np.float32)

    resolved, missing_indices = _lookup_cached_embeddings(texts)
    if missing_indices:
        if _device_queue is None:
            queue: asyncio.Queue[str] = asyncio.Queue()
            for device in embedding_devices():
                queue.put_nowait(device)
            _device_queue = queue
        missing_texts = [texts[index] for index in missing_indices]
        acquired = [await _device_queue.get()]
        # Opportunistically take other currently-idle GPUs.  Never wait for an
        # additional device after the first acquisition, which avoids two
        # concurrent calls each holding one GPU and deadlocking for the other.
        while len(acquired) < min(len(missing_texts), len(embedding_devices())):
            try:
                acquired.append(_device_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        shards = [list(range(offset, len(missing_texts), len(acquired)))
                  for offset in range(len(acquired))]
        try:
            shard_vectors = await asyncio.gather(*(
                asyncio.to_thread(
                    _encode_on_device,
                    device,
                    [missing_texts[index] for index in shard],
                )
                for device, shard in zip(acquired, shards)
            ))
        finally:
            for device in acquired:
                _device_queue.put_nowait(device)
        computed = np.empty((len(missing_texts), 1024), dtype=np.float32)
        for shard, vectors in zip(shards, shard_vectors):
            if vectors.shape != (len(shard), 1024):
                raise RuntimeError(
                    f"Unexpected embedding shard shape {vectors.shape}; expected "
                    f"({len(shard)}, 1024)"
                )
            computed[shard] = vectors
        if computed.shape != (len(missing_texts), 1024):
            raise RuntimeError(
                f"Unexpected embedding shape {computed.shape}; expected "
                f"({len(missing_texts)}, 1024)"
            )
        _store_cached_embeddings(missing_texts, computed)
        for index, vector in zip(missing_indices, computed):
            resolved[index] = vector

    result = np.stack([vector for vector in resolved if vector is not None]).astype(
        np.float32, copy=False
    )
    if result.shape != (len(texts), 1024):
        raise RuntimeError(
            f"Embedding assembly failed: got {result.shape}, expected ({len(texts)}, 1024)"
        )
    log_every = int(os.getenv("EMBEDDING_CACHE_LOG_EVERY", "100000"))
    stats = embedding_cache_stats()
    total = stats["hits"] + stats["misses"]
    if log_every > 0 and total and total % log_every < len(texts):
        LOGGER.info("Embedding cache stats: %s", stats)
    return result


async def _reserve_llm_request_slot() -> None:
    """Enforce the shared API key's request-rate limit across async workers."""
    global _llm_rate_lock, _llm_last_request
    if _llm_rate_lock is None:
        _llm_rate_lock = asyncio.Lock()
    interval = float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "3.2"))
    async with _llm_rate_lock:
        now = time.monotonic()
        ready_at = max(_llm_last_request + interval, _llm_cooldown_until)
        if ready_at > now:
            await asyncio.sleep(ready_at - now)
        _llm_last_request = time.monotonic()


async def _apply_llm_cooldown(seconds: float) -> None:
    global _llm_rate_lock, _llm_cooldown_until
    if _llm_rate_lock is None:
        _llm_rate_lock = asyncio.Lock()
    async with _llm_rate_lock:
        _llm_cooldown_until = max(
            _llm_cooldown_until, time.monotonic() + seconds
        )


async def llm_complete(prompt: str, system_prompt=None, history_messages=None, **kwargs):
    kwargs.pop("hashing_kv", None)
    attempts = int(os.getenv("LLM_RATE_LIMIT_RETRIES", "6"))
    for attempt in range(attempts):
        await _reserve_llm_request_slot()
        try:
            return await openai_complete_if_cache(
                os.getenv("LLM_MODEL", "qwen-chat"),
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages or [],
                base_url=os.getenv(
                    "OPENAI_BASE_URL", "https://api.llm.ustc.edu.cn/v1"
                ),
                api_key=_api_key(),
                **kwargs,
            )
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code != 429 or attempt + 1 >= attempts:
                raise
            cooldown = float(os.getenv("LLM_RATE_LIMIT_COOLDOWN_SECONDS", "65"))
            LOGGER.warning(
                "API request limit reached; cooling down %.1fs before retry %d/%d",
                cooldown,
                attempt + 2,
                attempts,
            )
            await _apply_llm_cooldown(cooldown)
    raise RuntimeError("unreachable LLM retry state")


def build_rag() -> LightRAG:
    _configure_nano_vectordb_load()
    STORAGE.mkdir(parents=True, exist_ok=True)
    return LightRAG(
        working_dir=str(STORAGE),
        embedding_func=EmbeddingFunc(
            embedding_dim=1024,
            max_token_size=8192,
            func=embed_texts,
            model_name="BAAI/bge-m3",
        ),
        llm_model_func=llm_complete,
        llm_model_name=os.getenv("LLM_MODEL", "qwen-chat"),
        llm_model_max_async=2,
        embedding_func_max_async=int(
            os.getenv("EMBEDDING_MAX_ASYNC", str(len(embedding_devices())))
        ),
        default_embedding_timeout=int(os.getenv("EMBEDDING_TIMEOUT", "180")),
        embedding_batch_num=int(os.getenv("LIGHTRAG_EMBEDDING_BATCH_NUM", "64")),
        chunk_token_size=1000,
        chunk_overlap_token_size=100,
        top_k=20,
        chunk_top_k=10,
        max_entity_tokens=4000,
        max_relation_tokens=4000,
        max_total_tokens=40000,
    )


async def retrieve(rag: LightRAG, query: str, mode: str = "mix") -> str:
    result = await rag.aquery(
        query,
        QueryParam(
            mode=mode,
            only_need_context=True,
            top_k=20,
            chunk_top_k=10,
            max_entity_tokens=4000,
            max_relation_tokens=4000,
            max_total_tokens=40000,
            enable_rerank=False,
        ),
    )
    return result if isinstance(result, str) else str(result)


async def generate_answer_with_config(
    query: str,
    context: str,
    *,
    model: str,
    api_base: str,
    api_key: str,
) -> str:
    """Generate an optional answer with the caller-provided OpenAI-compatible API."""
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=api_base.rstrip("/"),
        timeout=float(os.getenv("ANSWER_API_TIMEOUT_SECONDS", "180")),
    )
    try:
        response = await client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You must answer only from the supplied retrieval context. "
                        "If the context is insufficient, say so explicitly."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Query:\n{query}\n\nRetrieval context:\n{context}",
                },
            ],
        )
        return response.choices[0].message.content or ""
    finally:
        await client.close()

