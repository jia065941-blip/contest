"""Soft policy distillation from frozen V12-R3 logits into Qwen3 LoRA."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Iterable

from .counterfactual_data import ACTION_MIRROR, mirror_observation
from .features import serialize_chunk_observation
from .train_chunk_lora import ACTION_LABELS, _token_contract


SCHEMA_VERSION = "qwen-motion-soft-distill-lora-v1"


def _load(path: Path) -> list[dict[str, Any]]:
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
    ) + "ACT:"


def _encode(tokenizer: Any, row: dict[str, Any], max_length: int) -> dict[str, Any]:
    ids = tokenizer.encode(_prompt(tokenizer, row), add_special_tokens=False)
    if len(ids) > max_length:
        raise ValueError(
            f"sample {row['sample_id']} needs {len(ids)} tokens; max_length={max_length}"
        )
    return {
        "input_ids": ids,
        "teacher_logits": [float(value) for value in row["teacher_logits"]],
        "teacher_action": int(row["teacher_action"]),
        "action_mask": [bool(value) for value in row["action_mask"]],
        "sample_id": row["sample_id"],
    }


def _collate(torch: Any, rows: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    length = max(len(row["input_ids"]) for row in rows)
    ids, attention = [], []
    for row in rows:
        padding = length - len(row["input_ids"])
        ids.append([pad_id] * padding + row["input_ids"])
        attention.append([0] * padding + [1] * len(row["input_ids"]))
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
        "teacher_logits": torch.tensor(
            [row["teacher_logits"] for row in rows], dtype=torch.float32
        ),
        "teacher_actions": torch.tensor(
            [row["teacher_action"] for row in rows], dtype=torch.long
        ),
        "action_masks": torch.tensor(
            [row["action_mask"] for row in rows], dtype=torch.bool
        ),
    }


def _loss(
    torch: Any,
    student_logits: Any,
    teacher_logits: Any,
    action_masks: Any,
    teacher_actions: Any,
    *,
    temperature: float,
    hard_weight: float,
) -> tuple[Any, Any, Any]:
    negative = torch.finfo(torch.float32).min
    student = student_logits.float().masked_fill(~action_masks, negative)
    teacher = teacher_logits.float().masked_fill(~action_masks, negative)
    teacher_probability = torch.softmax(teacher / temperature, dim=-1)
    student_log_probability = torch.log_softmax(student / temperature, dim=-1)
    soft = torch.nn.functional.kl_div(
        student_log_probability,
        teacher_probability,
        reduction="batchmean",
    ) * (temperature**2)
    hard = torch.nn.functional.cross_entropy(student, teacher_actions)
    total = (1.0 - hard_weight) * soft + hard_weight * hard
    return total, soft, hard


def _mirror_row(row: dict[str, Any], suffix: str) -> dict[str, Any]:
    if row.get("mirrored"):
        raise ValueError("mirror source must be unmirrored")
    mirrored = dict(row)
    mirrored["sample_id"] = f"{row['sample_id']}-{suffix}"
    mirrored["mirrored"] = True
    mirrored["observation"] = [
        float(value) for value in mirror_observation(row["observation"])
    ]
    mirrored["action_mask"] = list(reversed(row["action_mask"]))
    mirrored["teacher_logits"] = list(reversed(row["teacher_logits"]))
    mirrored["teacher_probabilities"] = list(
        reversed(row["teacher_probabilities"])
    )
    mirrored["teacher_action"] = ACTION_MIRROR[int(row["teacher_action"])]
    allowed = [
        index for index, value in enumerate(mirrored["action_mask"]) if value
    ]
    mirrored["messages"] = [
        row["messages"][0],
        {
            "role": "user",
            "content": serialize_chunk_observation(
                mirrored["observation"], 1, allowed
            ),
        },
        {"role": "assistant", "content": f"ACT:{mirrored['teacher_action']}"},
    ]
    return mirrored


def _eval_mirrors(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    paired = []
    for row in rows:
        paired.append(row)
        paired.append(_mirror_row(row, "eval-mirror"))
    return paired


def _mirror_consistency_loss(
    torch: Any,
    original_logits: Any,
    mirrored_logits: Any,
    original_masks: Any,
    *,
    temperature: float = 1.0,
) -> Any:
    """Symmetric KL after mapping mirrored left/right logits back to original space."""
    negative = torch.finfo(torch.float32).min
    original = original_logits.float().masked_fill(~original_masks, negative)
    aligned_mirror = mirrored_logits.float().flip(-1).masked_fill(
        ~original_masks, negative
    )
    original_log = torch.log_softmax(original / temperature, dim=-1)
    mirror_log = torch.log_softmax(aligned_mirror / temperature, dim=-1)
    original_probability = original_log.exp()
    mirror_probability = mirror_log.exp()
    forward = torch.nn.functional.kl_div(
        original_log, mirror_probability.detach(), reduction="batchmean"
    )
    reverse = torch.nn.functional.kl_div(
        mirror_log, original_probability.detach(), reduction="batchmean"
    )
    return 0.5 * (forward + reverse) * (temperature**2)


def _evaluate(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    label_ids: list[int],
    batch_size: int,
    max_length: int,
    temperature: float,
) -> dict[str, Any]:
    started = time.time()
    correct = 0
    kl_total = 0.0
    student_counts: Counter[int] = Counter()
    predictions: dict[str, int] = {}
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
        masks = torch.tensor(
            [row["action_mask"] for row in batch_rows],
            dtype=torch.bool,
            device=model.device,
        )
        teacher_logits = torch.tensor(
            [row["teacher_logits"] for row in batch_rows],
            dtype=torch.float32,
            device=model.device,
        )
        with torch.inference_mode():
            student_logits = model(
                **encoded, use_cache=False, logits_to_keep=1
            ).logits[:, -1, label_ids]
            _, soft, _ = _loss(
                torch,
                student_logits,
                teacher_logits,
                masks,
                torch.tensor(
                    [row["teacher_action"] for row in batch_rows],
                    dtype=torch.long,
                    device=model.device,
                ),
                temperature=temperature,
                hard_weight=0.0,
            )
        negative = torch.finfo(torch.float32).min
        predicted = torch.argmax(student_logits.float().masked_fill(~masks, negative), dim=-1)
        kl_total += float(soft.item()) * len(batch_rows)
        for row, action in zip(batch_rows, predicted.tolist()):
            action = int(action)
            correct += int(action == int(row["teacher_action"]))
            student_counts[action] += 1
            predictions[row["sample_id"]] = action
    pairs = consistent = 0
    by_state: dict[str, dict[bool, int]] = {}
    for row in rows:
        by_state.setdefault(row["source_state_sha256"], {})[bool(row["mirrored"])] = predictions[
            row["sample_id"]
        ]
    for pair in by_state.values():
        if False in pair and True in pair:
            pairs += 1
            consistent += int(pair[True] == ACTION_MIRROR[pair[False]])
    return {
        "rows": len(rows),
        "maps": sorted({row["map"] for row in rows}),
        "teacher_action_accuracy": correct / len(rows),
        "mean_temperature_kl": kl_total / len(rows),
        "student_action_counts": {str(action): student_counts[action] for action in range(3)},
        "mirror_pairs": pairs,
        "mirror_consistency": consistent / pairs if pairs else None,
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--max-train-samples", type=int, default=4000)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--hard-loss-weight", type=float, default=0.0)
    parser.add_argument("--mirror-consistency-weight", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--no-eval-mirror", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    if not 0.0 <= args.hard_loss_weight <= 1.0:
        parser.error("--hard-loss-weight must be in [0,1]")
    if args.mirror_consistency_weight < 0.0:
        parser.error("--mirror-consistency-weight must be non-negative")
    args.output.mkdir(parents=True)

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-4B soft distillation")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    label_ids, _prefix_ids = _token_contract(tokenizer)
    train_path = args.data_root / "train.jsonl"
    validation_path = args.data_root / "validation.jsonl"
    train_rows = _sample(_load(train_path), args.max_train_samples, args.seed)
    eval_original = _sample(_load(validation_path), args.max_eval_samples, args.seed + 1)
    eval_rows = eval_original if args.no_eval_mirror else _eval_mirrors(eval_original)
    encoded = [_encode(tokenizer, row, args.max_length) for row in train_rows]
    encoded_mirrors = None
    if args.mirror_consistency_weight > 0.0:
        encoded_mirrors = [
            _encode(tokenizer, _mirror_row(row, "train-mirror"), args.max_length)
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
    if args.init_adapter is not None:
        if not args.init_adapter.is_dir():
            parser.error("--init-adapter must be an existing adapter directory")
        model = PeftModel.from_pretrained(
            model, args.init_adapter, is_trainable=True
        )
    else:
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
        temperature=args.temperature,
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
        math.ceil(len(encoded) / args.batch_size) / args.gradient_accumulation
    )
    total_updates = updates_per_epoch * args.epochs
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
                source_batch = [encoded[index] for index in indices]
                if encoded_mirrors is not None:
                    source_batch.extend(encoded_mirrors[index] for index in indices)
                batch = _collate(torch, source_batch, tokenizer.pad_token_id)
                batch = {key: value.to(model.device) for key, value in batch.items()}
                teacher_logits = batch.pop("teacher_logits")
                teacher_actions = batch.pop("teacher_actions")
                action_masks = batch.pop("action_masks")
                student_logits = model(
                    **batch, use_cache=False, logits_to_keep=1
                ).logits[:, -1, label_ids]
                loss, soft, hard = _loss(
                    torch,
                    student_logits,
                    teacher_logits,
                    action_masks,
                    teacher_actions,
                    temperature=args.temperature,
                    hard_weight=args.hard_loss_weight,
                )
                mirror_consistency = torch.zeros((), device=model.device)
                if encoded_mirrors is not None:
                    pair_count = len(indices)
                    original_masks = action_masks[:pair_count]
                    aligned_mirror_masks = action_masks[pair_count:].flip(-1)
                    if not torch.equal(original_masks, aligned_mirror_masks):
                        raise RuntimeError("mirrored action masks do not align")
                    mirror_consistency = _mirror_consistency_loss(
                        torch,
                        student_logits[:pair_count],
                        student_logits[pair_count:],
                        original_masks,
                    )
                    loss = loss + args.mirror_consistency_weight * mirror_consistency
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
                        "last_soft_kl": float(soft.detach().item()),
                        "last_hard_ce": float(hard.detach().item()),
                        "last_mirror_consistency": float(
                            mirror_consistency.detach().item()
                        ),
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
        temperature=args.temperature,
    )
    (args.output / "trained.json").write_text(
        json.dumps(trained, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    source_manifest = json.loads((args.data_root / "manifest.json").read_text())
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "horizon": 1,
        "base_model": str(args.model.resolve()),
        "init_adapter": (
            str(args.init_adapter.resolve()) if args.init_adapter is not None else None
        ),
        "data_root": str(args.data_root.resolve()),
        "teacher_model_sha256": source_manifest["teacher_model_sha256"],
        "train_sha256": _sha256(train_path),
        "validation_sha256": _sha256(validation_path),
        "seed": args.seed,
        "train_rows": len(train_rows),
        "evaluation_original_rows": len(eval_original),
        "evaluation_rows": len(eval_rows),
        "temperature": args.temperature,
        "hard_loss_weight": args.hard_loss_weight,
        "mirror_consistency_weight": args.mirror_consistency_weight,
        "train_mirror_augmentation": encoded_mirrors is not None,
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
            "soft policy distillation remains imitation of the frozen PPO teacher",
            "H=1 isolates teacher-distribution learning from open-loop chunk prediction",
            "held-out M01/M02 evaluation is required before native takeover",
        ],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"baseline": baseline, "trained": trained}, ensure_ascii=False))


if __name__ == "__main__":
    main()
