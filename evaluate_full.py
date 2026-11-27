from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

from lightrag import QueryParam


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.core import build_rag, llm_complete


DOMAINS = (
    ("OER知识推理.jsonl", "OER知识推理", 79),
    ("数据库调用.jsonl", "数据库调用", 72),
    ("煤化工催化剂.jsonl", "煤化工催化剂", 114),
    ("酶的定向改造.jsonl", "酶的定向改造", 39),
)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


async def retrieve_one(
    rag, item: dict, index: int, semaphore: asyncio.Semaphore
) -> dict:
    started = time.perf_counter()
    async with semaphore:
        response = await rag.aquery_data(
            item["query"],
            QueryParam(
                mode="mix",
                top_k=20,
                chunk_top_k=10,
                max_entity_tokens=4000,
                max_relation_tokens=4000,
                max_total_tokens=400000,
                enable_rerank=False,
            ),
        )
    if response.get("status") != "success":
        raise RuntimeError(f"Retrieval failed: {response}")
    chunks = response.get("data", {}).get("chunks", [])
    if len(chunks) < 10:
        raise RuntimeError(f"query {index} returned only {len(chunks)} chunks")
    candidates = [
        {
            "rank": rank,
            "content": chunk.get("content", ""),
            "file_path": chunk.get("file_path", ""),
            "chunk_id": chunk.get("chunk_id", ""),
            "reference_id": chunk.get("reference_id", ""),
        }
        for rank, chunk in enumerate(chunks[:10], 1)
    ]
    return {
        "source_index": index,
        "question_id": item.get("question_id"),
        "topic": item.get("topic"),
        "query": item["query"],
        "gold_context": item.get("context", ""),
        "candidates": candidates,
        "retrieval_seconds": round(time.perf_counter() - started, 3),
        "metadata": response.get("metadata", {}),
    }


async def run_retrieval(
    testset_dir: Path, output_dir: Path, concurrency: int
) -> dict:
    raw_dir = output_dir / "full_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    started_all = time.perf_counter()
    rag = build_rag()
    await rag.initialize_storages()
    load_seconds = time.perf_counter() - started_all
    summary = {"index_load_seconds": round(load_seconds, 3), "domains": {}}
    semaphore = asyncio.Semaphore(concurrency)
    try:
        for filename, _, expected in DOMAINS:
            rows = read_jsonl(testset_dir / filename)
            if len(rows) != expected:
                raise ValueError(f"{filename}: expected {expected}, got {len(rows)}")
            output = raw_dir / filename
            completed = {
                int(row["source_index"]): row
                for row in (read_jsonl(output) if output.exists() else [])
            }
            domain_started = time.perf_counter()
            tasks = [
                asyncio.create_task(retrieve_one(rag, item, index, semaphore))
                for index, item in enumerate(rows)
                if index not in completed
            ]
            for task in asyncio.as_completed(tasks):
                record = await task
                completed[int(record["source_index"])] = record
                write_jsonl(output, [completed[i] for i in sorted(completed)])
                print(f"RETRIEVED {filename} {len(completed)}/{len(rows)}", flush=True)
            ordered = [completed[i] for i in range(len(rows))]
            summary["domains"][filename] = {
                "queries": len(ordered),
                "mean_retrieval_seconds": round(
                    statistics.mean(row["retrieval_seconds"] for row in ordered), 3
                ),
                "wall_seconds": round(time.perf_counter() - domain_started, 3),
                "output": str(output),
            }
    finally:
        await rag.finalize_storages()
    summary["total_wall_seconds"] = round(time.perf_counter() - started_all, 3)
    (raw_dir / "generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def validate_results(directory: Path, require_judgments: bool = False) -> None:
    total = 0
    for filename, _, expected in DOMAINS:
        rows = read_jsonl(directory / filename)
        assert len(rows) == expected, (filename, len(rows), expected)
        assert [int(row["source_index"]) for row in rows] == list(range(expected))
        assert all(len(row["candidates"]) == 10 for row in rows)
        assert all(row.get("gold_context") for row in rows)
        if require_judgments:
            assert all(
                [int(c["judgment"]["rank"]) for c in row["candidates"]]
                == list(range(1, 11))
                for row in rows
            )
        total += len(rows)
    assert total == 304
    print(f"VALID_ALL queries={total} candidates={total * 10}")


def tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[\w]+", text or "", re.UNICODE) if len(token) >= 3]


def keyword_recall(gold: str, retrieved: str) -> tuple[float, int, int]:
    gold_tokens = {token.lower() for token in tokens(gold)}
    if not gold_tokens:
        return 1.0, 0, 0
    retrieved_low = retrieved.lower()
    hits = sum(token in retrieved_low for token in gold_tokens)
    return hits / len(gold_tokens), hits, len(gold_tokens)


def aggregate_keyword(rows: list[dict]) -> dict:
    result = {"queries": len(rows)}
    for k in (5, 10):
        values = [row[f"keyword_recall_at_{k}"] for row in rows]
        result[f"keyword_recall_at_{k}"] = round(statistics.mean(values), 6)
        result[f"keyword_recall_at_{k}_median"] = round(statistics.median(values), 6)
        result[f"keyword_recall_at_{k}_min"] = round(min(values), 6)
        result[f"keyword_recall_at_{k}_max"] = round(max(values), 6)
    return result


def run_keyword_scoring(output_dir: Path) -> dict:
    raw_dir = output_dir / "full_raw"
    scored_dir = output_dir / "full_benchmark_scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "definition": "unique gold-context tokens length >=3 found in Top-K content",
        "domains": {},
    }
    all_rows = []
    for filename, _, _ in DOMAINS:
        scored = []
        for row in read_jsonl(raw_dir / filename):
            result = dict(row)
            for k in (5, 10):
                joined = "\n".join(c["content"] for c in row["candidates"][:k])
                ratio, hits, total = keyword_recall(row["gold_context"], joined)
                result[f"keyword_recall_at_{k}"] = ratio
                result[f"keyword_hits_at_{k}"] = hits
                result[f"keyword_total_at_{k}"] = total
            scored.append(result)
        write_jsonl(scored_dir / filename, scored)
        summary["domains"][filename] = aggregate_keyword(scored)
        all_rows.extend(scored)
    summary["overall"] = aggregate_keyword(all_rows)
    (scored_dir / "benchmark_recall_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def grams(text: str) -> set[str]:
    value = re.sub(r"\s+", "", text.lower())
    return {value[i : i + 3] for i in range(max(0, len(value) - 2))}


def best_excerpt(content: str, gold: str, size: int = 3200) -> str:
    if len(content) <= size:
        return content
    gold_grams = grams(gold)
    step = max(400, size // 4)
    starts = range(0, len(content), step)
    return max(
        (content[start : start + size] for start in starts),
        key=lambda window: len(grams(window) & gold_grams),
    )


def parse_json_response(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    payload = fenced.group(1) if fenced else text[text.find("{") : text.rfind("}") + 1]
    return json.loads(payload)


async def judge_one(record: dict, semaphore: asyncio.Semaphore) -> dict:
    gold = record["gold_context"]
    candidates = [
        {
            "rank": item["rank"],
            "file_path": item.get("file_path", ""),
            "excerpt": best_excerpt(item["content"], gold),
        }
        for item in record["candidates"]
    ]
    prompt = (
        f"Query:\n{record['query']}\n\nGold context:\n{gold}\n\n"
        "Retrieved candidates:\n"
        + json.dumps(candidates, ensure_ascii=False)
        + "\n\nJudge every candidate independently. A candidate is relevant only when it "
        "contains the same concrete entities, relations, values, procedures, API fields, "
        "or answer-bearing facts as the gold context. Broad topical similarity is not enough. "
        'Return strict JSON: {"judgments":[{"rank":1,"relevant":true,'
        '"confidence":0.0,"reason":"short Chinese reason"}, ...]}. '
        "Return exactly ranks 1 through 10 and no other text."
    )
    system = (
        "You are a strict retrieval relevance assessor. Compare retrieved evidence with "
        "the gold context; do not answer the query or infer missing facts."
    )
    started = time.perf_counter()
    last_error = None
    for _ in range(2):
        try:
            async with semaphore:
                response = await llm_complete(
                    prompt, system_prompt=system, temperature=0, max_tokens=2500
                )
            judgments = parse_json_response(response)["judgments"]
            if [int(item["rank"]) for item in judgments] != list(range(1, 11)):
                raise ValueError("invalid judgment ranks")
            break
        except Exception as exc:
            last_error = exc
    else:
        raise RuntimeError(f"judge failed after retry: {last_error}")
    return {
        **record,
        "candidates": [
            {**candidate, "judgment": judgment}
            for candidate, judgment in zip(record["candidates"], judgments)
        ],
        "judge_seconds": round(time.perf_counter() - started, 3),
        "judge_model": os.getenv("LLM_MODEL", "qwen-chat"),
        "judge_policy": "strict_same_facts_not_broad_topic",
    }


def judgment_metrics(rows: list[dict]) -> dict:
    result = {"queries": len(rows)}
    for k in (5, 10):
        counts = [
            sum(bool(c["judgment"]["relevant"]) for c in row["candidates"][:k])
            for row in rows
        ]
        result[f"recall_at_{k}"] = round(sum(c > 0 for c in counts) / len(rows), 4)
        result[f"precision_at_{k}"] = round(sum(counts) / (len(rows) * k), 4)
        result[f"mean_relevant_at_{k}"] = round(sum(counts) / len(rows), 4)
    return result


async def run_judging(output_dir: Path, concurrency: int) -> dict:
    raw_dir = output_dir / "full_raw"
    judged_dir = output_dir / "full_llm_judged"
    judged_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    started = time.perf_counter()
    summary = {"domains": {}}
    all_rows = []
    for filename, _, _ in DOMAINS:
        source_rows = read_jsonl(raw_dir / filename)
        output = judged_dir / filename
        completed = {
            int(row["source_index"]): row
            for row in (read_jsonl(output) if output.exists() else [])
        }
        tasks = [
            asyncio.create_task(judge_one(row, semaphore))
            for row in source_rows
            if int(row["source_index"]) not in completed
        ]
        for task in asyncio.as_completed(tasks):
            row = await task
            completed[int(row["source_index"])] = row
            write_jsonl(output, [completed[i] for i in sorted(completed)])
            print(f"JUDGED {filename} {len(completed)}/{len(source_rows)}", flush=True)
        ordered = [completed[i] for i in range(len(source_rows))]
        summary["domains"][filename] = judgment_metrics(ordered)
        all_rows.extend(ordered)
    summary["overall"] = judgment_metrics(all_rows)
    summary["total_wall_seconds"] = round(time.perf_counter() - started, 3)
    (judged_dir / "judgment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def write_report(output_dir: Path) -> None:
    generation = json.loads(
        (output_dir / "full_raw" / "generation_summary.json").read_text("utf-8")
    )
    keyword = json.loads(
        (output_dir / "full_benchmark_scored" / "benchmark_recall_summary.json").read_text("utf-8")
    )
    judged = json.loads(
        (output_dir / "full_llm_judged" / "judgment_summary.json").read_text("utf-8")
    )
    keyword_rows = []
    judged_rows = []
    for filename, label, count in DOMAINS:
        k = keyword["domains"][filename]
        j = judged["domains"][filename]
        keyword_rows.append(
            f"| {label} | {count} | {pct(k['keyword_recall_at_5'])} | {pct(k['keyword_recall_at_10'])} |"
        )
        judged_rows.append(
            f"| {label} | {count} | {round(j['recall_at_5'] * count)}（{pct(j['recall_at_5'])}） "
            f"| {round(j['recall_at_10'] * count)}（{pct(j['recall_at_10'])}） |"
        )
    ko = keyword["overall"]
    jo = judged["overall"]
    keyword_rows.append(
        f"| **全量宏平均** | **304** | **{pct(ko['keyword_recall_at_5'])}** | **{pct(ko['keyword_recall_at_10'])}** |"
    )
    judged_rows.append(
        f"| **全量** | **304** | **{round(jo['recall_at_5'] * 304)}（{pct(jo['recall_at_5'])}）** "
        f"| **{round(jo['recall_at_10'] * 304)}（{pct(jo['recall_at_10'])}）** |"
    )
    report = f"""# method lightrag 全量检索评测报告

## 关键词召回率

$$
\\operatorname{{关键词召回率@K}}(q)=
\\frac{{|\\{{g\\in G(q)\\mid g\\text{{ 是前 }}K\\text{{ 条召回正文的子串}}\\}}|}}{{|G(q)|}}
$$

| 领域 | 测试题数 | 关键词召回率@5 | 关键词召回率@10 |
|---|---:|---:|---:|
{chr(10).join(keyword_rows)}

## 大模型证据级匹配评判

| 领域 | 测试题数 | Top-5 高匹配 | Top-10 高匹配 |
|---|---:|---:|---:|
{chr(10).join(judged_rows)}

## 数据与运行

- 数据：`data/testset/` 下 4 个 JSONL，共 304 题；`system` 不参与评测。
- 检索：method lightrag `mix` 模式，每题 Top-10。
- 召回墙钟：{generation['total_wall_seconds']:.3f} 秒；索引加载 {generation['index_load_seconds']:.3f} 秒。
- 大模型评判墙钟：{judged['total_wall_seconds']:.3f} 秒。
"""
    (output_dir / "FULL_EVALUATION_REPORT.md").write_text(report, encoding="utf-8")


async def async_main(args: argparse.Namespace) -> None:
    stages = set(args.stages)
    if "retrieval" in stages:
        await run_retrieval(args.testset_dir, args.output_dir, args.concurrency)
    if stages.intersection({"retrieval", "keyword", "judge"}):
        validate_results(args.output_dir / "full_raw")
    if "keyword" in stages:
        run_keyword_scoring(args.output_dir)
    if "judge" in stages:
        await run_judging(args.output_dir, args.judge_concurrency)
    if "judge" in stages:
        validate_results(args.output_dir / "full_llm_judged", require_judgments=True)
    if "report" in stages:
        write_report(args.output_dir)
    print("FULL_EVALUATION_COMPLETE")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete 304-query evaluation")
    parser.add_argument(
        "--testset-dir",
        type=Path,
        default=Path(os.getenv("LIGHTRAG_TESTSET_DIR", ROOT / "data" / "testset")),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "recall_eval"
    )
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--judge-concurrency", type=int, default=2)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("retrieval", "keyword", "judge", "report"),
        default=("retrieval", "keyword", "judge", "report"),
    )
    args = parser.parse_args()
    args.testset_dir = args.testset_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
