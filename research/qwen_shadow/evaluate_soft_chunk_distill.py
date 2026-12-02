"""Evaluate an H=4 soft-chunk adapter on an untouched JSONL split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .train_chunk_lora import _token_contract
from .train_soft_chunk_distill_lora import (
    _eval_mirrors,
    _evaluate,
    _load,
    _sample,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--no-mirror", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    args.output.mkdir(parents=True)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-4B evaluation")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    label_ids, prefix_ids = _token_contract(tokenizer)
    original = _sample(_load(args.input), args.max_samples, args.seed)
    rows = original if args.no_mirror else _eval_mirrors(original)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model.eval()
    metrics = _evaluate(
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        label_ids=label_ids,
        prefix_ids=prefix_ids,
        batch_size=args.batch_size,
        max_length=args.max_length,
        temperature=args.temperature,
    )
    manifest = {
        "schema_version": "qwen-motion-soft-chunk-evaluation-v1",
        "status": "complete",
        "base_model": str(args.model.resolve()),
        "adapter": str(args.adapter.resolve()),
        "input": str(args.input.resolve()),
        "input_sha256": _sha256(args.input),
        "seed": args.seed,
        "original_rows": len(original),
        "evaluated_rows": len(rows),
        "mirror_augmentation": not args.no_mirror,
        "temperature": args.temperature,
        "metrics": metrics,
        "scope": "offline held-out sequence-distillation evaluation; not native score evidence",
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
