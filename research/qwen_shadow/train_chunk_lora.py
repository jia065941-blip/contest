"""Train Qwen3 LoRA to emit a fixed-length ``ACT:dddd`` PPO action chunk."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterable

from .counterfactual_data import ACTION_MIRROR, mirror_observation
from .features import serialize_chunk_observation


SCHEMA_VERSION = "qwen-motion-chunk-lora-v1"
ACTION_LABELS = ("0", "1", "2")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sample(rows: list[dict[str, Any]], maximum: int, seed: int) -> list[dict[str, Any]]:
    if maximum <= 0 or len(rows) <= maximum:
        return rows
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            f"{seed}:{row['sample_id']}".encode("ascii")
        ).digest(),
    )[:maximum]


def _batches(rows: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def _prompt(tokenizer: Any, row: dict[str, Any]) -> str:
    return tokenizer.apply_chat_template(
        row["messages"][:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _token_contract(tokenizer: Any) -> tuple[list[int], list[int]]:
    label_ids = []
    for label in ACTION_LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"action label {label!r} is not one token: {ids}")
        label_ids.append(int(ids[0]))
    prefix_ids = tokenizer.encode("ACT:", add_special_tokens=False)
    if not prefix_ids:
        raise ValueError("ACT prefix tokenization is empty")
    return label_ids, [int(value) for value in prefix_ids]


def _encode_row(
    tokenizer: Any,
    row: dict[str, Any],
    label_ids: list[int],
    prefix_ids: list[int],
    max_length: int,
) -> dict[str, Any]:
    prompt_ids = tokenizer.encode(_prompt(tokenizer, row), add_special_tokens=False)
    actions = [int(action) for action in row["teacher_actions"]]
    if len(actions) != int(row["horizon"]) or any(action not in (0, 1, 2) for action in actions):
        raise ValueError(f"invalid teacher chunk in {row['sample_id']}")
    digit_ids = [label_ids[action] for action in actions]
    input_ids = prompt_ids + prefix_ids + digit_ids
    if len(input_ids) > max_length:
        raise ValueError(
            f"sample {row['sample_id']} needs {len(input_ids)} tokens; max_length={max_length}"
        )
    labels = [-100] * (len(prompt_ids) + len(prefix_ids)) + digit_ids
    return {
        "input_ids": input_ids,
        "labels": labels,
        "sample_id": row["sample_id"],
    }


def _collate(torch: Any, rows: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    length = max(len(row["input_ids"]) for row in rows)
    input_ids, labels, attention = [], [], []
    for row in rows:
        padding = length - len(row["input_ids"])
        input_ids.append([pad_id] * padding + row["input_ids"])
        labels.append([-100] * padding + row["labels"])
        attention.append([0] * padding + [1] * len(row["input_ids"]))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def _mirror_eval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    paired = []
    for row in rows:
        if row.get("mirrored"):
            raise ValueError("validation source must contain original rows only")
        paired.append(row)
        mirrored = dict(row)
        mirrored["sample_id"] = f"{row['sample_id']}-eval-mirror"
        mirrored["mirrored"] = True
        mirrored["observation"] = mirror_observation(row["observation"])
        mirrored["action_mask"] = list(reversed(row["action_mask"]))
        mirrored["teacher_actions"] = [
            ACTION_MIRROR[int(action)] for action in row["teacher_actions"]
        ]
        mirrored["teacher_action_masks"] = [
            list(reversed(mask)) for mask in row["teacher_action_masks"]
        ]
        mirrored["teacher_target"] = "ACT:" + "".join(
            map(str, mirrored["teacher_actions"])
        )
        allowed = [index for index, value in enumerate(mirrored["action_mask"]) if value]
        mirrored["messages"] = [
            row["messages"][0],
            {
                "role": "user",
                "content": serialize_chunk_observation(
                    mirrored["observation"], int(row["horizon"]), allowed
                ),
            },
            {"role": "assistant", "content": mirrored["teacher_target"]},
        ]
        paired.append(mirrored)
    return paired


def _predict(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    row: dict[str, Any],
    label_ids: list[int],
    prefix_ids: list[int],
    max_length: int,
) -> list[int]:
    prompt_ids = tokenizer.encode(_prompt(tokenizer, row), add_special_tokens=False)
    generated: list[int] = []
    horizon = int(row["horizon"])
    for position in range(horizon):
        ids = prompt_ids + prefix_ids + [label_ids[action] for action in generated]
        if len(ids) > max_length:
            raise ValueError("evaluation prompt exceeds max_length")
        inputs = torch.tensor([ids], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits[
                0, -1, label_ids
            ].float()
        if position == 0:
            mask = row["action_mask"]
            for action in range(3):
                if not mask[action]:
                    logits[action] = -torch.inf
        generated.append(int(torch.argmax(logits).item()))
    return generated


def _evaluate(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    label_ids: list[int],
    prefix_ids: list[int],
    max_length: int,
) -> dict[str, Any]:
    started = time.time()
    correct_chunks = 0
    correct_positions: Counter[int] = Counter()
    predictions: dict[str, list[int]] = {}
    model.eval()
    for row in rows:
        predicted = _predict(
            torch=torch,
            model=model,
            tokenizer=tokenizer,
            row=row,
            label_ids=label_ids,
            prefix_ids=prefix_ids,
            max_length=max_length,
        )
        teacher = [int(action) for action in row["teacher_actions"]]
        correct_chunks += int(predicted == teacher)
        for position, (actual, expected) in enumerate(zip(predicted, teacher)):
            correct_positions[position] += int(actual == expected)
        predictions[row["sample_id"]] = predicted
    horizon = int(rows[0]["horizon"])
    mirror_pairs = mirror_consistent = 0
    by_source: dict[str, dict[bool, list[int]]] = defaultdict(dict)
    for row in rows:
        by_source[row["source_state_sha256"]][bool(row["mirrored"])] = predictions[
            row["sample_id"]
        ]
    for pair in by_source.values():
        if False in pair and True in pair:
            mirror_pairs += 1
            mirror_consistent += int(
                pair[True] == [ACTION_MIRROR[action] for action in pair[False]]
            )
    return {
        "rows": len(rows),
        "horizon": horizon,
        "maps": sorted({row["map"] for row in rows}),
        "exact_chunk_accuracy": correct_chunks / len(rows),
        "position_accuracy": [correct_positions[pos] / len(rows) for pos in range(horizon)],
        "mean_action_accuracy": sum(correct_positions.values()) / (len(rows) * horizon),
        "mirror_pairs": mirror_pairs,
        "mirror_consistency": mirror_consistent / mirror_pairs if mirror_pairs else None,
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--max-train-samples", type=int, default=4000)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--no-eval-mirror", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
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

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-4B chunk LoRA training")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    label_ids, prefix_ids = _token_contract(tokenizer)

    train_path = args.data_root / "train.jsonl"
    validation_path = args.data_root / "validation.jsonl"
    train_rows = _sample(_load_rows(train_path), args.max_train_samples, args.seed)
    eval_original = _sample(
        _load_rows(validation_path), args.max_eval_samples, args.seed + 1
    )
    eval_rows = eval_original if args.no_eval_mirror else _mirror_eval_rows(eval_original)
    horizons = {int(row["horizon"]) for row in train_rows + eval_rows}
    if len(horizons) != 1:
        raise ValueError(f"dataset must have one fixed horizon, got {sorted(horizons)}")
    encoded = [
        _encode_row(tokenizer, row, label_ids, prefix_ids, args.max_length)
        for row in train_rows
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
        prefix_ids=prefix_ids,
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
    batches_per_epoch = math.ceil(len(encoded) / args.batch_size)
    total_updates = math.ceil(batches_per_epoch / args.gradient_accumulation) * args.epochs
    update = 0
    losses: list[float] = []
    started = time.time()
    history_path = args.output / "train_history.jsonl"
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with history_path.open("x", encoding="utf-8") as history:
        for epoch in range(args.epochs):
            order = list(range(len(encoded)))
            random.Random(args.seed + epoch).shuffle(order)
            micro_batches = list(_batches(order, args.batch_size))
            for micro_index, indices in enumerate(micro_batches):
                batch = _collate(
                    torch, [encoded[index] for index in indices], tokenizer.pad_token_id
                )
                batch = {key: value.to(model.device) for key, value in batch.items()}
                result = model(**batch, use_cache=False)
                loss = result.loss
                (loss / args.gradient_accumulation).backward()
                losses.append(float(loss.detach().item()))
                sync = (
                    (micro_index + 1) % args.gradient_accumulation == 0
                    or micro_index + 1 == len(micro_batches)
                )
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
        prefix_ids=prefix_ids,
        max_length=args.max_length,
    )
    (args.output / "trained.json").write_text(
        json.dumps(trained, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "horizon": next(iter(horizons)),
        "base_model": str(args.model.resolve()),
        "data_root": str(args.data_root.resolve()),
        "train_sha256": _sha256(train_path),
        "validation_sha256": _sha256(validation_path),
        "seed": args.seed,
        "train_rows": len(train_rows),
        "evaluation_original_rows": len(eval_original),
        "evaluation_rows": len(eval_rows),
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
            "PPO behavioral cloning cannot exceed its teacher by construction",
            "later chunk actions are open-loop predictions and require runtime interruption gates",
            "native held-out evaluation is required before promotion",
        ],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"baseline": baseline, "trained": trained}, ensure_ascii=False))


if __name__ == "__main__":
    main()
