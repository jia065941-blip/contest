"""Train and evaluate a small Qwen3 motion-action LoRA adapter.

The base model stays immutable.  Only the LoRA weights are optimized, and the
causal-LM loss is applied to the single legal action token (0, 1, or 2).
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterable

from .counterfactual_data import ACTION_MIRROR, mirror_observation
from .features import serialize_observation


ACTION_LABELS = ("0", "1", "2")
SCHEMA_VERSION = "qwen-motion-lora-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _stable_sample(
    rows: list[dict[str, Any]], maximum: int | None, seed: int
) -> list[dict[str, Any]]:
    if maximum is None or maximum <= 0 or len(rows) <= maximum:
        return rows
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{seed}:{row['sample_id']}".encode("ascii")
        ).digest(),
    )[:maximum]


def _with_eval_mirrors(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add an exact legal-observation mirror for structural evaluation only."""

    paired: list[dict[str, Any]] = []
    for row in rows:
        if row.get("mirrored"):
            raise ValueError("evaluation input must contain original, unmirrored rows")
        paired.append(row)
        mirrored = dict(row)
        mirrored["sample_id"] = f"{row['sample_id']}-eval-mirror"
        mirrored["mirrored"] = True
        mirrored["observation"] = mirror_observation(row["observation"])
        mirrored["action_mask"] = list(reversed(row["action_mask"]))
        mirrored["teacher_action"] = ACTION_MIRROR[int(row["teacher_action"])]
        mirrored["messages"] = [
            row["messages"][0],
            {"role": "user", "content": serialize_observation(mirrored["observation"])},
            {"role": "assistant", "content": str(mirrored["teacher_action"])},
        ]
        paired.append(mirrored)
    return paired


def _prompt(tokenizer: Any, row: dict[str, Any]) -> str:
    return tokenizer.apply_chat_template(
        row["messages"][:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _encode_train_row(
    tokenizer: Any, row: dict[str, Any], label_ids: list[int], max_length: int
) -> dict[str, Any]:
    prompt_ids = tokenizer.encode(_prompt(tokenizer, row), add_special_tokens=False)
    action = int(row["teacher_action"])
    if action not in (0, 1, 2):
        raise ValueError(f"invalid action: {action}")
    if len(prompt_ids) > max_length:
        raise ValueError(
            f"sample {row['sample_id']} needs {len(prompt_ids)} tokens; "
            f"max_length={max_length}"
        )
    return {
        "input_ids": prompt_ids,
        "target_action": action,
        "sample_id": row["sample_id"],
        "teacher_action": action,
        "action_mask": [int(value) for value in row["action_mask"]],
        "mirrored": bool(row["mirrored"]),
        "source_state_sha256": row["source_state_sha256"],
        "map": row["map"],
    }


def _batches(rows: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _collate_train(torch: Any, rows: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    length = max(len(row["input_ids"]) for row in rows)
    input_ids = []
    attention_mask = []
    targets = []
    action_masks = []
    for row in rows:
        padding = length - len(row["input_ids"])
        # Left padding makes the final position the action-prediction position
        # for every row, including batches larger than one.
        input_ids.append([pad_id] * padding + row["input_ids"])
        attention_mask.append([0] * padding + [1] * len(row["input_ids"]))
        targets.append(row["target_action"])
        action_masks.append(row["action_mask"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "targets": torch.tensor(targets, dtype=torch.long),
        "action_masks": torch.tensor(action_masks, dtype=torch.bool),
    }


def _evaluate(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    label_ids: list[int],
    batch_size: int,
    max_length: int,
) -> dict[str, Any]:
    started = time.time()
    predictions: dict[str, int] = {}
    teacher_counts: Counter[int] = Counter()
    prediction_counts: Counter[int] = Counter()
    correct = 0
    legal = 0
    margins: list[float] = []
    model.eval()
    for batch_rows in _batches(rows, batch_size):
        prompts = [_prompt(tokenizer, row) for row in batch_rows]
        encoded = tokenizer(
            prompts,
            padding=True,
            truncation=False,
            max_length=max_length,
            return_tensors="pt",
        ).to(model.device)
        if encoded["input_ids"].shape[1] > max_length:
            raise ValueError("evaluation prompt exceeds max_length")
        with torch.inference_mode():
            logits = model(
                **encoded, use_cache=False, logits_to_keep=1
            ).logits[:, -1, label_ids].float()
        for index, row in enumerate(batch_rows):
            action_logits = logits[index].clone()
            mask = row["action_mask"]
            for action in range(3):
                if not mask[action]:
                    action_logits[action] = -torch.inf
            prediction = int(torch.argmax(action_logits).item())
            teacher = int(row["teacher_action"])
            probabilities = torch.softmax(action_logits, dim=-1)
            ordered = torch.sort(probabilities, descending=True).values
            margins.append(float((ordered[0] - ordered[1]).item()))
            correct += int(prediction == teacher)
            legal += int(bool(mask[prediction]))
            teacher_counts[teacher] += 1
            prediction_counts[prediction] += 1
            predictions[row["sample_id"]] = prediction

    mirror_pairs = 0
    mirror_consistent = 0
    by_state: dict[str, dict[bool, int]] = {}
    for row in rows:
        by_state.setdefault(row["source_state_sha256"], {})[bool(row["mirrored"])] = predictions[
            row["sample_id"]
        ]
    for pair in by_state.values():
        if False in pair and True in pair:
            mirror_pairs += 1
            mirror_consistent += int(pair[True] == (2 - pair[False]))
    return {
        "rows": len(rows),
        "maps": sorted({row["map"] for row in rows}),
        "accuracy": correct / len(rows),
        "legal_rate": legal / len(rows),
        "teacher_action_counts": {str(i): teacher_counts[i] for i in range(3)},
        "prediction_action_counts": {str(i): prediction_counts[i] for i in range(3)},
        "mean_confidence_margin": sum(margins) / len(margins),
        "mirror_pairs": mirror_pairs,
        "mirror_consistency": (
            mirror_consistent / mirror_pairs if mirror_pairs else None
        ),
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--max-train-samples", type=int, default=2000)
    parser.add_argument("--max-eval-samples", type=int, default=1000)
    parser.add_argument("--no-eval-mirror", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    args.output.mkdir(parents=True)

    # Delay heavyweight imports until the output path and arguments are valid.
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-4B LoRA training")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    label_ids = []
    for label in ACTION_LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"action label {label!r} is not one token: {ids}")
        label_ids.append(int(ids[0]))

    train_path = args.data_root / "train.jsonl"
    validation_path = args.data_root / "validation.jsonl"
    train_rows = _stable_sample(_load_rows(train_path), args.max_train_samples, args.seed)
    eval_rows_original = _stable_sample(
        _load_rows(validation_path), args.max_eval_samples, args.seed + 1
    )
    eval_rows = (
        eval_rows_original
        if args.no_eval_mirror
        else _with_eval_mirrors(eval_rows_original)
    )
    train_encoded = [
        _encode_train_row(tokenizer, row, label_ids, args.max_length) for row in train_rows
    ]
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    baseline = _evaluate(
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        rows=eval_rows,
        label_ids=label_ids,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
    )
    (args.output / "baseline.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    updates_per_epoch = math.ceil(
        math.ceil(len(train_encoded) / args.batch_size) / args.gradient_accumulation
    )
    total_updates = updates_per_epoch * args.epochs
    update = 0
    losses: list[float] = []
    history_path = args.output / "train_history.jsonl"
    started = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with history_path.open("x", encoding="utf-8") as history:
        for epoch in range(args.epochs):
            order = list(range(len(train_encoded)))
            random.Random(args.seed + epoch).shuffle(order)
            micro_batches = list(_batches(order, args.batch_size))
            for micro_index, indices in enumerate(micro_batches):
                batch = _collate_train(
                    torch, [train_encoded[index] for index in indices], tokenizer.pad_token_id
                )
                batch = {key: value.to(model.device) for key, value in batch.items()}
                sync = (
                    (micro_index + 1) % args.gradient_accumulation == 0
                    or micro_index + 1 == len(micro_batches)
                )
                targets = batch.pop("targets")
                action_masks = batch.pop("action_masks")
                with nullcontext():
                    result = model(**batch, use_cache=False, logits_to_keep=1)
                    action_logits = result.logits[:, -1, label_ids].float()
                    action_logits = action_logits.masked_fill(~action_masks, -torch.inf)
                    loss = torch.nn.functional.cross_entropy(action_logits, targets)
                    (loss / args.gradient_accumulation).backward()
                losses.append(float(loss.detach().item()))
                if not sync:
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
                if update == 1 or update % args.log_every == 0 or update == total_updates:
                    record = {
                        "epoch": epoch + 1,
                        "update": update,
                        "total_updates": total_updates,
                        "recent_mean_loss": sum(losses[-args.gradient_accumulation :])
                        / min(len(losses), args.gradient_accumulation),
                        "elapsed_seconds": time.time() - started,
                    }
                    history.write(json.dumps(record, separators=(",", ":")) + "\n")
                    history.flush()
                    print(json.dumps(record), flush=True)

    adapter_dir = args.output / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    trained = _evaluate(
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        rows=eval_rows,
        label_ids=label_ids,
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
    )
    (args.output / "trained.json").write_text(
        json.dumps(trained, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "base_model": str(args.model.resolve()),
        "data_root": str(args.data_root.resolve()),
        "train_sha256": _sha256(train_path),
        "validation_sha256": _sha256(validation_path),
        "seed": args.seed,
        "train_rows": len(train_rows),
        "evaluation_original_rows": len(eval_rows_original),
        "evaluation_rows": len(eval_rows),
        "evaluation_mirror_augmentation": not args.no_eval_mirror,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "trainable_parameters": trainable,
            "total_parameters": total,
        },
        "baseline": baseline,
        "trained": trained,
        "elapsed_seconds": time.time() - started,
        "limitations": [
            "PPO behavioral cloning does not establish counterfactual action optimality",
            "this pilot is not authorized for online simulator control",
            "promotion requires held-out-map shadow and full native takeover evaluation",
        ],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"baseline": baseline, "trained": trained}, ensure_ascii=False))


if __name__ == "__main__":
    main()
