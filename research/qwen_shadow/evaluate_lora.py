"""Compare the base Qwen motion model and a LoRA adapter on a held-out split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from .train_lora import _evaluate, _load_rows, _sha256, _stable_sample, _with_eval_mirrors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261108)
    parser.add_argument("--maps", nargs="+")
    parser.add_argument("--no-mirror", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    args.output.mkdir(parents=True)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-4B LoRA evaluation")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    label_ids = []
    for label in ("0", "1", "2"):
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"action label is not one token: {label!r} -> {ids}")
        label_ids.append(int(ids[0]))
    source_rows = _load_rows(args.input)
    if args.maps:
        requested_maps = set(args.maps)
        source_rows = [row for row in source_rows if row["map"] in requested_maps]
        missing_maps = requested_maps - {row["map"] for row in source_rows}
        if missing_maps:
            raise ValueError(f"input has no rows for maps: {sorted(missing_maps)}")
    original = _stable_sample(source_rows, args.max_samples, args.seed)
    rows = original if args.no_mirror else _with_eval_mirrors(original)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    baseline = _evaluate(
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        label_ids=label_ids,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    trained = _evaluate(
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        label_ids=label_ids,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    payload = {
        "schema_version": "qwen-motion-lora-evaluation-v1",
        "status": "complete",
        "base_model": str(args.model.resolve()),
        "adapter": str(args.adapter.resolve()),
        "input": str(args.input.resolve()),
        "input_sha256": _sha256(args.input),
        "seed": args.seed,
        "requested_maps": sorted(args.maps) if args.maps else None,
        "original_rows": len(original),
        "mirror_augmentation": not args.no_mirror,
        "baseline": baseline,
        "trained": trained,
        "accuracy_delta": trained["accuracy"] - baseline["accuracy"],
        "created_unix": time.time(),
        "limitation": "offline PPO imitation is not a full-simulation takeover result",
    }
    (args.output / "evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
