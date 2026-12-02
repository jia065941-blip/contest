from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import json
import threading
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import serialize_observation
from .knowledge import KnowledgeBase


MODEL_PATH = Path(
    os.environ.get(
        "QWEN3_MODEL_PATH",
        "/home/ubuntu/yunpan/contest-cz/runtime/qwen3-4b/model",
    )
)
ADAPTER_PATH_TEXT = os.environ.get("QWEN3_ADAPTER_PATH", "").strip()
ADAPTER_PATH = Path(ADAPTER_PATH_TEXT) if ADAPTER_PATH_TEXT else None


def _adapter_manifest() -> dict:
    if ADAPTER_PATH is None:
        return {}
    path = ADAPTER_PATH.parent / "manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


ADAPTER_MANIFEST = _adapter_manifest()
CHUNK_SCHEMAS = {
    "qwen-motion-chunk-lora-v1",
    "qwen-motion-soft-distill-lora-v1",
    "qwen-motion-soft-chunk-distill-lora-v1",
}
PROMPT_PROFILE = (
    "soft-chunk-h1-v1"
    if ADAPTER_MANIFEST.get("schema_version") == "qwen-motion-soft-distill-lora-v1"
    else "rules-sft-v1" if ADAPTER_PATH is not None else "rules-icl-v1"
)


def _rule_demonstration_messages(knowledge: KnowledgeBase) -> list[dict[str, str]]:
    """Build mirror-symmetric ICL examples from the executable legal rules."""

    base = [0.0] * 85
    base[0] = base[2] = base[5] = base[79] = base[82] = 1.0
    left_threat = list(base)
    left_threat[6:15] = [1.0, 0.05, 0.5, 0.866, 0.3, 0.5, 0.1, 0.05, 1.0]
    right_threat = list(left_threat)
    right_threat[8] *= -1.0
    messages: list[dict[str, str]] = []
    for observation in (base, left_threat, right_threat):
        messages.extend(
            [
                {"role": "user", "content": serialize_observation(observation)},
                {
                    "role": "assistant",
                    "content": str(knowledge.decide(observation).action),
                },
            ]
        )
    return messages


class ScoreItem(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    state_text: str = Field(min_length=1, max_length=16000)
    allowed_actions: list[Literal[0, 1, 2]] = Field(default_factory=lambda: [0, 1, 2])


class ScoreRequest(BaseModel):
    knowledge_version: str
    items: list[ScoreItem] = Field(min_length=1, max_length=512)


class ChunkItem(BaseModel):
    request_id: str = Field(min_length=1, max_length=128)
    state_text: str = Field(min_length=1, max_length=16000)
    allowed_actions: list[Literal[0, 1, 2]] = Field(default_factory=lambda: [0, 1, 2])


class ChunkRequest(BaseModel):
    knowledge_version: str
    horizon: int = Field(default=4, ge=1, le=16)
    items: list[ChunkItem] = Field(min_length=1, max_length=512)


class ModelRuntime:
    def __init__(self) -> None:
        self.knowledge = KnowledgeBase()
        self.demonstrations = (
            [] if ADAPTER_PATH is not None else _rule_demonstration_messages(self.knowledge)
        )
        self.model = None
        self.tokenizer = None
        self.label_ids: list[int] = []
        self.loaded_at = 0.0
        self.inference_lock = threading.Lock()

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not MODEL_PATH.is_dir():
            raise FileNotFoundError(f"Qwen model directory is missing: {MODEL_PATH}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable to the Qwen service")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH, local_files_only=True, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.label_ids = []
        for label in ("0", "1", "2"):
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(f"action label {label!r} is not one token: {ids}")
            self.label_ids.append(int(ids[0]))
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        if ADAPTER_PATH is not None:
            from peft import PeftModel

            if not ADAPTER_PATH.is_dir():
                raise FileNotFoundError(f"Qwen adapter directory is missing: {ADAPTER_PATH}")
            self.model = PeftModel.from_pretrained(
                self.model, ADAPTER_PATH, is_trainable=False
            )
        self.model.eval()
        self.loaded_at = time.time()

    def score(self, items: list[ScoreItem]) -> tuple[list[dict], float]:
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("model is not loaded")
        prompts = []
        for item in items:
            messages = [
                {"role": "system", "content": self.knowledge.prompt()},
                *self.demonstrations,
                {"role": "user", "content": item.state_text},
            ]
            prompts.append(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(self.model.device)
        started = time.perf_counter()
        with self.inference_lock, torch.inference_mode():
            logits = self.model(
                **encoded, use_cache=False, logits_to_keep=1
            ).logits[:, -1, self.label_ids]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        rows = []
        for index, item in enumerate(items):
            allowed = set(item.allowed_actions)
            if not allowed:
                allowed = {1}
            action_logits = logits[index].float().clone()
            for action in range(3):
                if action not in allowed:
                    action_logits[action] = -torch.inf
            probabilities = torch.softmax(action_logits, dim=-1).cpu().tolist()
            action = int(torch.argmax(action_logits).item())
            ordered = sorted(probabilities, reverse=True)
            rows.append(
                {
                    "request_id": item.request_id,
                    "action": action,
                    "probabilities": probabilities,
                    "confidence_margin": ordered[0] - ordered[1],
                }
            )
        return rows, elapsed_ms

    def chunk(self, items: list[ChunkItem], horizon: int) -> tuple[list[dict], float]:
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("model is not loaded")
        prompts = []
        for item in items:
            messages = [
                {"role": "system", "content": self.knowledge.chunk_prompt(horizon)},
                {"role": "user", "content": item.state_text},
            ]
            chat = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(chat + "ACT:")
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(self.model.device)
        actions: list[list[int]] = [[] for _ in items]
        probabilities: list[list[list[float]]] = [[] for _ in items]
        started = time.perf_counter()
        with self.inference_lock, torch.inference_mode():
            result = self.model(**encoded, use_cache=True, logits_to_keep=1)
            logits = result.logits[:, -1, self.label_ids].float()
            cache = result.past_key_values
            attention_mask = encoded["attention_mask"]
            for position in range(horizon):
                step_logits = logits.clone()
                if position == 0:
                    for index, item in enumerate(items):
                        allowed = set(item.allowed_actions) or {1}
                        for action in range(3):
                            if action not in allowed:
                                step_logits[index, action] = -torch.inf
                step_probabilities = torch.softmax(step_logits, dim=-1)
                selected = torch.argmax(step_logits, dim=-1)
                for index, action in enumerate(selected.tolist()):
                    actions[index].append(int(action))
                    probabilities[index].append(step_probabilities[index].cpu().tolist())
                if position + 1 == horizon:
                    break
                next_ids = torch.tensor(
                    [[self.label_ids[int(action)]] for action in selected.tolist()],
                    dtype=torch.long,
                    device=self.model.device,
                )
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            dtype=attention_mask.dtype,
                            device=attention_mask.device,
                        ),
                    ],
                    dim=1,
                )
                result = self.model(
                    input_ids=next_ids,
                    attention_mask=attention_mask,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                logits = result.logits[:, -1, self.label_ids].float()
                cache = result.past_key_values
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        rows = []
        for index, item in enumerate(items):
            rows.append(
                {
                    "request_id": item.request_id,
                    "act": "ACT:" + "".join(map(str, actions[index])),
                    "actions": actions[index],
                    "probabilities": probabilities[index],
                }
            )
        return rows, elapsed_ms


runtime = ModelRuntime()


@asynccontextmanager
async def lifespan(_: FastAPI):
    runtime.load()
    yield


app = FastAPI(title="Qwen3-4B motion shadow", version="1", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    import torch

    return {
        "status": "ready" if runtime.model is not None else "loading",
        "model_path": str(MODEL_PATH),
        "adapter_path": str(ADAPTER_PATH) if ADAPTER_PATH is not None else None,
        "knowledge_version": runtime.knowledge.version,
        "knowledge_sha256": runtime.knowledge.sha256,
        "prompt_profile": PROMPT_PROFILE,
        "adapter_schema": ADAPTER_MANIFEST.get("schema_version"),
        "chunk_horizon": ADAPTER_MANIFEST.get("horizon"),
        "chunk_ready": ADAPTER_MANIFEST.get("schema_version") in CHUNK_SCHEMAS,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "loaded_at": runtime.loaded_at,
    }


@app.post("/v1/shadow/score")
def score(request: ScoreRequest) -> dict:
    if request.knowledge_version != runtime.knowledge.version:
        raise HTTPException(
            status_code=409,
            detail=f"knowledge version mismatch: {request.knowledge_version}",
        )
    rows, elapsed_ms = runtime.score(request.items)
    return {
        "model": "Qwen3-4B",
        "knowledge_version": runtime.knowledge.version,
        "knowledge_sha256": runtime.knowledge.sha256,
        "prompt_profile": PROMPT_PROFILE,
        "batch_size": len(rows),
        "model_forward_ms": elapsed_ms,
        "results": rows,
    }


@app.post("/v1/motion/chunk")
def motion_chunk(request: ChunkRequest) -> dict:
    if request.knowledge_version != runtime.knowledge.version:
        raise HTTPException(
            status_code=409,
            detail=f"knowledge version mismatch: {request.knowledge_version}",
        )
    adapter_schema = ADAPTER_MANIFEST.get("schema_version")
    if adapter_schema not in CHUNK_SCHEMAS:
        raise HTTPException(
            status_code=409,
            detail="loaded adapter is not a supported trained chunk adapter",
        )
    trained_horizon = int(ADAPTER_MANIFEST.get("horizon", -1))
    if request.horizon != trained_horizon:
        raise HTTPException(
            status_code=409,
            detail=f"adapter horizon is {trained_horizon}, request is {request.horizon}",
        )
    rows, elapsed_ms = runtime.chunk(request.items, request.horizon)
    return {
        "model": "Qwen3-4B",
        "adapter_schema": adapter_schema,
        "knowledge_version": runtime.knowledge.version,
        "knowledge_sha256": runtime.knowledge.sha256,
        "horizon": request.horizon,
        "batch_size": len(rows),
        "model_forward_ms": elapsed_ms,
        "results": rows,
    }

