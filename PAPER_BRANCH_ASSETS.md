# Paper branch external assets

The `paper` branch preserves the source code, Skill definitions, experiment
configuration, frozen `merged_hp_seed2_20261101` release, PPO checkpoint,
manifests, reports, and compact research artifacts from `contest-cz`.

The following local runtime artifacts are intentionally not committed because
they are generated, machine-specific, or exceed GitHub's ordinary file limit:

- `runtime/qwen3-4b/model/`: Qwen3-4B base-model files;
- `runtime/qwen3-4b/data/`: generated SFT, DAgger, and counterfactual datasets;
- `runtime/qwen3-4b/adapters/`: local experimental LoRA adapters;
- `runtime/qwen3-4b/env/`, `cache/`, `logs/`, `tmp/`, and PID files;
- repository-wide `results/`, virtual environments, caches, and simulator
  runtime output already covered by `.gitignore`.

## Base model identity

The local runtime used:

```text
model: Qwen/Qwen3-4B
revision: 1cfa9a7208912126459214e8b04321603b3df60c
format: safetensors
dtype: bfloat16
```

The retained file `runtime/qwen3-4b/manifest.json` records the original model
shard sizes and SHA-256 hashes. Download the pinned upstream revision onto a
data disk and verify it against that manifest before running Qwen experiments.

## Frozen high-score release

The non-Qwen frozen release is retained at:

```text
releases/merged_hp_seed2_20261101/
```

It contains the A00-A11 opening plans, frozen selector result, event Skills,
HP tree, V12-R3 PPO checkpoint, dependency archives, provenance, validation,
and historical evidence. Its recorded old-simulator seed-2 20-map reference
mean is `99.42779973649539`; this is historical evidence rather than a fresh
Ultra-simulator result.
