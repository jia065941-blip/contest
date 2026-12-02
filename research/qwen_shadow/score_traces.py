from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import urllib.request

from .features import serialize_observation
from .knowledge import KnowledgeBase


def _post(endpoint: str, payload: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/shadow/score",
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _rows(root: Path):
    for path in sorted(root.rglob("trace-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = hashlib.sha256(
                    f"{path.relative_to(root)}:{line_number}:{row['state_sha256']}".encode()
                ).hexdigest()
                yield identity, path, line_number, row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18080")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--recompute-knowledge",
        action="store_true",
        help="explicitly recompute current rule metadata for older legal observations",
    )
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 512:
        parser.error("--batch-size must be in [1, 512]")
    knowledge = KnowledgeBase()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    processed: set[str] = set()
    result_cache: dict[tuple[str, tuple[int, ...]], dict] = {}
    if args.output.exists():
        with args.output.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    processed.add(row["shadow_id"])
                    result_cache[
                        (row["state_sha256"], tuple(row["action_mask"]))
                    ] = {
                        "model": row["model"],
                        "knowledge_version": row["knowledge_version"],
                        "knowledge_sha256": row["knowledge_sha256"],
                        "prompt_profile": row.get("prompt_profile", "unknown"),
                        "action": row["qwen_action"],
                        "probabilities": row["qwen_probabilities"],
                        "confidence_margin": row["confidence_margin"],
                    }

    counters = Counter()
    margins: list[float] = []
    forwards: list[float] = []
    batch: list[tuple[str, Path, int, dict]] = []

    def write_result(
        stream, shadow_id: str, path: Path, line_number: int, source: dict, model: dict
    ) -> None:
        result = {
            "shadow_id": shadow_id,
            "source": str(path),
            "source_line": line_number,
            "model": model["model"],
            "knowledge_version": model["knowledge_version"],
            "knowledge_sha256": model["knowledge_sha256"],
            "prompt_profile": model.get("prompt_profile", "unknown"),
            "step": source["step"],
            "agent_id": source["agent_id"],
            "entity_id": source["entity_id"],
            "entity_type": source["entity_type"],
            "arm": source["arm"],
            "state_sha256": source["state_sha256"],
            "action_mask": source["action_mask"],
            "urgent_count": source["urgent_count"],
            "terminal_mode": source["terminal_mode"],
            "ppo_action": source["ppo_action"],
            "knowledge_action": source["knowledge_action"],
            "knowledge_reasons": source["knowledge_reasons"],
            "qwen_action": model["action"],
            "qwen_probabilities": model["probabilities"],
            "confidence_margin": model["confidence_margin"],
            "qwen_ppo_agree": model["action"] == source["ppo_action"],
            "qwen_knowledge_agree": model["action"] == source["knowledge_action"],
        }
        stream.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        counters["rows"] += 1
        counters["qwen_ppo_agree"] += int(result["qwen_ppo_agree"])
        counters["qwen_knowledge_agree"] += int(result["qwen_knowledge_agree"])
        counters[f"qwen_action_{model['action']}"] += 1
        margins.append(float(model["confidence_margin"]))

    def flush() -> None:
        if not batch:
            return
        items = []
        for shadow_id, _, _, row in batch:
            if row["knowledge_sha256"] != knowledge.sha256:
                raise ValueError("trace knowledge hash does not match scoring knowledge")
            items.append(
                {
                    "request_id": shadow_id,
                    "state_text": serialize_observation(row["observation"]),
                    "allowed_actions": [
                        index for index, allowed in enumerate(row["action_mask"]) if allowed
                    ],
                }
            )
        response = _post(
            args.endpoint,
            {
                "knowledge_version": knowledge.version,
                "items": items,
            },
            args.timeout,
        )
        by_id = {row["request_id"]: row for row in response["results"]}
        forwards.append(float(response["model_forward_ms"]))
        with args.output.open("a", encoding="utf-8") as stream:
            for shadow_id, path, line_number, source in batch:
                scored = by_id[shadow_id]
                model = {
                    "model": response["model"],
                    "knowledge_version": response["knowledge_version"],
                    "knowledge_sha256": response["knowledge_sha256"],
                    "prompt_profile": response.get("prompt_profile", "unknown"),
                    "action": scored["action"],
                    "probabilities": scored["probabilities"],
                    "confidence_margin": scored["confidence_margin"],
                }
                result_cache[
                    (source["state_sha256"], tuple(source["action_mask"]))
                ] = model
                write_result(stream, shadow_id, path, line_number, source, model)
        batch.clear()

    for item in _rows(args.input_root):
        if item[0] in processed:
            continue
        shadow_id, path, line_number, source = item
        if source["knowledge_sha256"] != knowledge.sha256:
            if not args.recompute_knowledge:
                raise ValueError(
                    "trace knowledge hash does not match scoring knowledge; "
                    "use --recompute-knowledge only when intentionally rescoring old observations"
                )
            decision = knowledge.decide(source["observation"])
            source = dict(source)
            source["knowledge_version"] = knowledge.version
            source["knowledge_sha256"] = knowledge.sha256
            source["knowledge_action"] = decision.action
            source["knowledge_reasons"] = list(decision.reasons)
            source["urgent_count"] = decision.urgent_count
            source["terminal_mode"] = decision.terminal_mode
            item = (shadow_id, path, line_number, source)
        cached = result_cache.get(
            (source["state_sha256"], tuple(source["action_mask"]))
        )
        if cached is not None:
            with args.output.open("a", encoding="utf-8") as stream:
                write_result(stream, shadow_id, path, line_number, source, cached)
            counters["inference_cache_hits"] += 1
            continue
        batch.append(item)
        if len(batch) >= args.batch_size:
            flush()
    flush()
    # Recompute report metrics from the durable output so a resumed run reports
    # the whole dataset rather than only rows added by the latest process.
    all_counters = Counter()
    all_margins: list[float] = []
    prompt_profiles: set[str] = set()
    with args.output.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            all_counters["rows"] += 1
            all_counters["qwen_ppo_agree"] += int(row["qwen_ppo_agree"])
            all_counters["qwen_knowledge_agree"] += int(
                row["qwen_knowledge_agree"]
            )
            all_counters[f"qwen_action_{row['qwen_action']}"] += 1
            all_margins.append(float(row["confidence_margin"]))
            prompt_profiles.add(row.get("prompt_profile", "unknown"))
    total = all_counters["rows"]
    summary = {
        "status": "complete",
        "rows": total,
        "new_rows": counters["rows"],
        "previously_scored_rows": len(processed),
        "qwen_ppo_agreement": all_counters["qwen_ppo_agree"] / total
        if total
        else None,
        "qwen_knowledge_agreement": all_counters["qwen_knowledge_agree"] / total
        if total
        else None,
        "qwen_action_counts": {
            str(action): all_counters[f"qwen_action_{action}"]
            for action in range(3)
        },
        "confidence_margin_mean": statistics.fmean(all_margins)
        if all_margins
        else None,
        "model_forward_ms_mean_per_batch": statistics.fmean(forwards)
        if forwards
        else None,
        "batches": len(forwards),
        "new_inference_cache_hits": counters["inference_cache_hits"],
        "inference_cache_entries": len(result_cache),
        "knowledge_version": knowledge.version,
        "knowledge_sha256": knowledge.sha256,
        "prompt_profiles": sorted(prompt_profiles),
    }
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()


