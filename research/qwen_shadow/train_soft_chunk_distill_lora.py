"""Train H=4 Qwen ACT chunks with PPO soft distributions at every position."""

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
from .train_chunk_lora import _token_contract
from .train_soft_distill_lora import _loss


SCHEMA_VERSION = "qwen-motion-soft-chunk-distill-lora-v1"


def _position_weighted_loss(
    torch: Any,
    student_logits: Any,
    teacher_logits: Any,
    action_masks: Any,
    *,
    temperature: float,
    first_position_weight: float,
) -> Any:
    negative = torch.finfo(torch.float32).min
    student = student_logits.float().masked_fill(~action_masks, negative)
    teacher = teacher_logits.float().masked_fill(~action_masks, negative)
    teacher_probability = torch.softmax(teacher / temperature, dim=-1)
    student_log_probability = torch.log_softmax(student / temperature, dim=-1)
    per_position = torch.nn.functional.kl_div(
        student_log_probability, teacher_probability, reduction="none"
    ).sum(dim=-1) * (temperature**2)
    weights = torch.ones(
        per_position.shape[-1], dtype=per_position.dtype, device=per_position.device
    )
    weights[0] = float(first_position_weight)
    return (per_position * weights.unsqueeze(0)).sum() / (
        per_position.shape[0] * weights.sum()
    )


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


def _chat_prompt(tokenizer: Any, row: dict[str, Any]) -> str:
    return tokenizer.apply_chat_template(
        row["messages"][:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _encode(
    tokenizer: Any,
    row: dict[str, Any],
    label_ids: list[int],
    prefix_ids: list[int],
    max_length: int,
) -> dict[str, Any]:
    prompt_ids = tokenizer.encode(_chat_prompt(tokenizer, row), add_special_tokens=False)
    actions = [int(value) for value in row["teacher_actions"]]
    input_ids = prompt_ids + prefix_ids + [label_ids[action] for action in actions]
    if len(input_ids) > max_length:
        raise ValueError(f"sample {row['sample_id']} exceeds max_length")
    return {
        "input_ids": input_ids,
        "teacher_actions": actions,
        "teacher_logits": row["teacher_logits_sequence"],
        "action_masks": row["teacher_action_masks"],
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
            [row["teacher_actions"] for row in rows], dtype=torch.long
        ),
        "action_masks": torch.tensor(
            [row["action_masks"] for row in rows], dtype=torch.bool
        ),
    }


def _eval_mirrors(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    paired = []
    for row in rows:
        if row.get("mirrored"):
            raise ValueError("evaluation source must be unmirrored")
        paired.append(row)
        mirrored = dict(row)
        mirrored["sample_id"] = f"{row['sample_id']}-eval-mirror"
        mirrored["mirrored"] = True
        mirrored["observation"] = [float(value) for value in mirror_observation(row["observation"])]
        mirrored["action_mask"] = list(reversed(row["action_mask"]))
        mirrored["teacher_action_masks"] = [
            list(reversed(mask)) for mask in row["teacher_action_masks"]
        ]
        mirrored["teacher_logits_sequence"] = [
            list(reversed(logits)) for logits in row["teacher_logits_sequence"]
        ]
        mirrored["teacher_probabilities_sequence"] = [
            list(reversed(values)) for values in row["teacher_probabilities_sequence"]
        ]
        mirrored["teacher_actions"] = [
            ACTION_MIRROR[int(action)] for action in row["teacher_actions"]
        ]
        mirrored["teacher_target"] = "ACT:" + "".join(
            map(str, mirrored["teacher_actions"])
        )
        allowed = [i for i, value in enumerate(mirrored["action_mask"]) if value]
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


def _evaluate(
    *,
    torch: Any,
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    label_ids: list[int],
    prefix_ids: list[int],
    batch_size: int,
    max_length: int,
    temperature: float,
) -> dict[str, Any]:
    started = time.time()
    horizon = int(rows[0]["horizon"])
    position_correct = [0] * horizon
    autoregressive_position_correct = [0] * horizon
    exact = 0
    kl_total = 0.0
    predictions: dict[str, list[int]] = {}
    model.eval()
    for batch_rows in _batches(rows, batch_size):
        encoded_rows = [
            _encode(tokenizer, row, label_ids, prefix_ids, max_length)
            for row in batch_rows
        ]
        batch = _collate(torch, encoded_rows, tokenizer.pad_token_id)
        batch = {key: value.to(model.device) for key, value in batch.items()}
        teacher_logits = batch.pop("teacher_logits")
        teacher_actions = batch.pop("teacher_actions")
        action_masks = batch.pop("action_masks")
        with torch.inference_mode():
            all_logits = model(**batch, use_cache=False).logits
            student = all_logits[:, -(horizon + 1) : -1, :][:, :, label_ids]
            _, soft, _ = _loss(
                torch,
                student.reshape(-1, 3),
                teacher_logits.reshape(-1, 3),
                action_masks.reshape(-1, 3),
                teacher_actions.reshape(-1),
                temperature=temperature,
                hard_weight=0.0,
            )
        negative = torch.finfo(torch.float32).min
        teacher_forced = torch.argmax(
            student.float().masked_fill(~action_masks, negative), dim=-1
        )
        kl_total += float(soft.item()) * len(batch_rows)
        for position in range(horizon):
            position_correct[position] += int(
                (teacher_forced[:, position] == teacher_actions[:, position]).sum().item()
            )

        prompts = [_chat_prompt(tokenizer, row) + "ACT:" for row in batch_rows]
        generated_input = tokenizer(
            prompts,
            padding=True,
            truncation=False,
            max_length=max_length,
            return_tensors="pt",
        ).to(model.device)
        generated: list[list[int]] = [[] for _ in batch_rows]
        with torch.inference_mode():
            result = model(**generated_input, use_cache=True, logits_to_keep=1)
            next_logits = result.logits[:, -1, label_ids].float()
            cache = result.past_key_values
            attention_mask = generated_input["attention_mask"]
            for position in range(horizon):
                if position == 0:
                    first_masks = torch.tensor(
                        [row["action_mask"] for row in batch_rows],
                        dtype=torch.bool,
                        device=model.device,
                    )
                    next_logits = next_logits.masked_fill(~first_masks, negative)
                selected = torch.argmax(next_logits, dim=-1)
                for index, action in enumerate(selected.tolist()):
                    generated[index].append(int(action))
                if position + 1 == horizon:
                    break
                next_ids = torch.tensor(
                    [[label_ids[int(action)]] for action in selected.tolist()],
                    dtype=torch.long,
                    device=model.device,
                )
                attention_mask = torch.cat(
                    [attention_mask, torch.ones_like(attention_mask[:, :1])], dim=1
                )
                result = model(
                    input_ids=next_ids,
                    attention_mask=attention_mask,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                next_logits = result.logits[:, -1, label_ids].float()
                cache = result.past_key_values
        for row, actions in zip(batch_rows, generated):
            teacher = [int(value) for value in row["teacher_actions"]]
            exact += int(actions == teacher)
            for position, (left, right) in enumerate(zip(actions, teacher)):
                autoregressive_position_correct[position] += int(left == right)
            predictions[row["sample_id"]] = actions
    pairs = consistent = 0
    by_state: dict[str, dict[bool, list[int]]] = {}
    for row in rows:
        by_state.setdefault(row["source_state_sha256"], {})[bool(row["mirrored"])] = predictions[
            row["sample_id"]
        ]
    for pair in by_state.values():
        if False in pair and True in pair:
            pairs += 1
            consistent += int(
                pair[True] == [ACTION_MIRROR[action] for action in pair[False]]
            )
    return {
        "rows": len(rows),
        "horizon": horizon,
        "maps": sorted({row["map"] for row in rows}),
        "teacher_forced_position_accuracy": [value / len(rows) for value in position_correct],
        "autoregressive_position_accuracy": [
            value / len(rows) for value in autoregressive_position_correct
        ],
        "exact_chunk_accuracy": exact / len(rows),
        "mean_temperature_kl": kl_total / len(rows),
        "mirror_pairs": pairs,
        "mirror_consistency": consistent / pairs if pairs else None,
        "elapsed_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--init-adapter", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--max-train-samples", type=int, default=2000)
    parser.add_argument("--max-eval-samples", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--first-position-weight", type=float, default=4.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--no-eval-mirror", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    if args.first_position_weight < 1.0:
        parser.error("--first-position-weight must be at least 1")
    args.output.mkdir(parents=True)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for H=4 soft chunk distillation")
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
    train_rows = _sample(_load(train_path), args.max_train_samples, args.seed)
    eval_original = _sample(_load(validation_path), args.max_eval_samples, args.seed + 1)
    eval_rows = eval_original if args.no_eval_mirror else _eval_mirrors(eval_original)
    horizon = int(train_rows[0]["horizon"])
    encoded = [
        _encode(tokenizer, row, label_ids, prefix_ids, args.max_length)
        for row in train_rows
    ]
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(
        base, args.init_adapter, is_trainable=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    baseline = _evaluate(
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        rows=eval_rows,
        label_ids=label_ids,
        prefix_ids=prefix_ids,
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
    losses = []
    started = time.time()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with (args.output / "train_history.jsonl").open("x", encoding="utf-8") as history:
        for epoch in range(args.epochs):
            order = list(range(len(encoded)))
            random.Random(args.seed + epoch).shuffle(order)
            micro_batches = list(_batches(order, args.batch_size))
            for micro_index, indices in enumerate(micro_batches):
                batch = _collate(
                    torch, [encoded[index] for index in indices], tokenizer.pad_token_id
                )
                batch = {key: value.to(model.device) for key, value in batch.items()}
                teacher_logits = batch.pop("teacher_logits")
                teacher_actions = batch.pop("teacher_actions")
                action_masks = batch.pop("action_masks")
                all_logits = model(**batch, use_cache=False).logits
                student = all_logits[:, -(horizon + 1) : -1, :][:, :, label_ids]
                loss = _position_weighted_loss(
                    torch,
                    student,
                    teacher_logits,
                    action_masks,
                    temperature=args.temperature,
                    first_position_weight=args.first_position_weight,
                )
                _, soft, hard = _loss(
                    torch,
                    student.reshape(-1, 3),
                    teacher_logits.reshape(-1, 3),
                    action_masks.reshape(-1, 3),
                    teacher_actions.reshape(-1),
                    temperature=args.temperature,
                    hard_weight=0.0,
                )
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
        "horizon": horizon,
        "base_model": str(args.model.resolve()),
        "init_adapter": str(args.init_adapter.resolve()),
        "data_root": str(args.data_root.resolve()),
        "teacher_model_sha256": source_manifest["teacher_model_sha256"],
        "train_sha256": _sha256(train_path),
        "validation_sha256": _sha256(validation_path),
        "seed": args.seed,
        "train_rows": len(train_rows),
        "evaluation_original_rows": len(eval_original),
        "evaluation_rows": len(eval_rows),
        "temperature": args.temperature,
        "first_position_weight": args.first_position_weight,
        "learning_rate": args.learning_rate,
        "gradient_accumulation": args.gradient_accumulation,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "baseline": baseline,
        "trained": trained,
        "elapsed_seconds": time.time() - started,
        "limitations": [
            "future PPO distributions are target-only and unavailable to Qwen online",
            "autoregressive errors can compound even when teacher-forced KL is low",
            "native held-out evaluation is required before promotion",
        ],
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"baseline": baseline, "trained": trained}, ensure_ascii=False))


if __name__ == "__main__":
    main()
