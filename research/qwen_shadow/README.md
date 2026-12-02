# Qwen3-4B motion shadow

This research overlay leaves the frozen V12-R3 action path unchanged. It captures the legal 85-feature actor observation, PPO action, action mask, and a versioned rule-engine decision. Qwen scoring happens after the native episode, in batches, so model latency and failures cannot alter simulator state or timing.

## Data-knowledge loop

1. `knowledge/rules_v1.json` is the executable and prompt-visible knowledge source.
2. Rules and the frozen controller generate provenance-rich trajectories.
3. `score_traces.py` adds Qwen action probabilities and disagreement labels.
4. Same-state LEFT/STRAIGHT/RIGHT counterfactual replay evaluates high-value disagreements.
5. A proposed rule is admitted only after the checks listed in `admission_policy`; the model never edits the active rule file directly.

The `rules-icl-v1` prompt profile also turns three executable, legal-observation
rule cases into in-context demonstrations: no threat, a left-side threat, and
its right-side mirror. This calibrates action-token semantics without using PPO
labels or privileged simulator state.

## Start the local model

```bash
chmod +x research/qwen_shadow/scripts/*.sh
research/qwen_shadow/scripts/start_server.sh
research/qwen_shadow/scripts/health.sh
```

The server binds only to `127.0.0.1:18080`. Set `QWEN3_GPU=1` (or another visible index) before starting to select a GPU.
The start script creates the persistent user service `qwen3-shadow.service`;
`stop_server.sh` stops that exact unit.
The model, Python environment, framework caches, logs, and temporary files are
all pinned below `/home/ubuntu/yunpan/contest-cz/runtime/qwen3-4b`; the system
disk is not used for model artifacts.

## Capture one frozen map without changing its actions

The SDK requires GLIBC 2.38 or newer while the host has GLIBC 2.35. Use the
existing trixie image through the supplied wrapper. It creates a 64 GiB,
executable container tmpfs and keeps durable traces on the `yunpan` mount:

```bash
research/qwen_shadow/scripts/run_capture_container.sh \
  --out /home/ubuntu/yunpan/contest-cz/results/qwen_shadow_e01 \
  --ram /dev/shm/qwen_shadow_e01 \
  --workers 2 --maps E01
```

Captured rows are placed below `OUT/qwen_shadow_inputs/`, outside the transient simulator tree.

## Score captured states

```bash
runtime/qwen3-4b/env/bin/python -m research.qwen_shadow.score_traces \
  --input-root results/qwen_shadow_e01/qwen_shadow_inputs \
  --output results/qwen_shadow_e01/qwen_shadow_results.jsonl \
  --batch-size 32
```

The output is append-resumable and is accompanied by a summary JSON. This is shadow evidence only; it does not show that Qwen can safely replace V12-R3.

High-confidence Qwen/knowledge disagreements can then be grouped into
non-executable rule proposals:

```bash
runtime/qwen3-4b/env/bin/python -m research.qwen_shadow.mine_candidates \
  --results results/qwen_shadow_e01/qwen_shadow_results.jsonl \
  --output results/qwen_shadow_e01/rule_candidates.json
```

Candidate generation never edits `knowledge/rules_v1.json`; counterfactual and
held-out evidence must be added by a later admission stage.

## Leakage-safe motion LoRA

`build_sft_data.py` admits only successful frozen-PPO map arms into training,
keeps whole maps in a single split, removes shared-fork duplicates/conflicts,
and applies left/right mirror augmentation only to the training split.  Rules
remain prompt-visible knowledge; after the rule-only native diagnostic failed,
they are not used as teacher action labels.

The LoRA trainer keeps the Qwen3-4B base weights immutable.  It optimizes a
three-action objective at the next-token position, applies the native action
mask in the loss, and evaluates exact observation mirrors before saving an
adapter:

```bash
CUDA_VISIBLE_DEVICES=1 runtime/qwen3-4b/env/bin/python \
  -m research.qwen_shadow.train_lora \
  --model runtime/qwen3-4b/model \
  --data-root runtime/qwen3-4b/data/motion_sft_e_v2_20261107 \
  --output runtime/qwen3-4b/adapters/motion_sft_e_pilot_v1_20261107
```

Use a separate held-out split for the final offline check:

```bash
CUDA_VISIBLE_DEVICES=1 runtime/qwen3-4b/env/bin/python \
  -m research.qwen_shadow.evaluate_lora \
  --model runtime/qwen3-4b/model \
  --adapter runtime/qwen3-4b/adapters/motion_sft_e_pilot_v1_20261107/adapter \
  --input runtime/qwen3-4b/data/motion_sft_e_v2_20261107/test.jsonl \
  --output results/qwen_shadow_lora_e04_pilot_v1_20261107
```

To expose an adapter through the localhost-only shadow service, pass it
explicitly; no adapter is silently promoted:

```bash
QWEN3_GPU=1 \
QWEN3_ADAPTER_PATH="$PWD/runtime/qwen3-4b/adapters/motion_sft_e_pilot_v1_20261107/adapter" \
  research/qwen_shadow/scripts/start_server.sh
```

The resulting `rules-sft-v1` service uses the same knowledge prompt as
training and omits the zero-shot ICL demonstrations.  The single-action
`/v1/shadow/score` endpoint remains passive; native takeover uses the separate
chunk adapter and endpoint below.

## H=4 PPO behavior-cloning takeover

The v2 capture keeps every Motion call, including one-hot action masks.  Build
fixed-horizon examples without future observations in the input:

```bash
runtime/qwen3-4b/env/bin/python \
  -m research.qwen_shadow.build_chunk_sft_data \
  --run-root results/qwen_shadow_e01_decisions_20261106 \
  --run-root results/qwen_shadow_multimap_ppo_20261107 \
  --output-root runtime/qwen3-4b/data/motion_chunk_h4_em_v1_20261107 \
  --train-maps E01 E02 --validation-maps E03 \
  --test-maps E04 M01 M02 --horizon 4
```

Old `qwen-shadow-v1` sources omit one-hot masks.  The builder admits only
exactly contiguous windows from those traces and records
`full_motion_stream_capture=false`; recapture with v2 before treating the
dataset as the final sequence corpus.

Train a chunk adapter.  Only the four action digits after the fixed `ACT:`
prefix contribute to the causal-LM loss:

```bash
CUDA_VISIBLE_DEVICES=1 runtime/qwen3-4b/env/bin/python \
  -m research.qwen_shadow.train_chunk_lora \
  --model runtime/qwen3-4b/model \
  --data-root runtime/qwen3-4b/data/motion_chunk_h4_em_v1_20261107 \
  --output runtime/qwen3-4b/adapters/motion_chunk_h4_e_pilot_v1_20261107 \
  --max-train-samples 1000 --max-eval-samples 250
```

Load that adapter explicitly and verify `chunk_ready=true` in `/health`:

```bash
research/qwen_shadow/scripts/stop_server.sh
QWEN3_GPU=1 \
QWEN3_ADAPTER_PATH="$PWD/runtime/qwen3-4b/adapters/motion_chunk_h4_e_pilot_v1_20261107/adapter" \
  research/qwen_shadow/scripts/start_server.sh
```

The experimental native override never calls PPO.  It executes cached actions
only while the legal mask, urgency count, terminal mode, and primary threat
side remain stable; a one-hot mask is executed directly and clears the cache.
The formal release network guard remains installed.  The override preserves a
pre-guard socket primitive and restricts it to a loopback HTTP endpoint.

```bash
QWEN_CHUNK_HORIZON=4 research/qwen_shadow/scripts/run_qwen_container.sh \
  --out results/qwen_chunk_h4_e04_native_v2_20261107 \
  --ram /dev/shm/qwen_chunk_h4_e04_native_v2_20261107 \
  --workers 2 --maps E04
```

The first pilot is an engineering success but a policy failure.  On E03 it
reached 50.8% exact four-action accuracy, 68.7% mean action accuracy, and 100%
mirror consistency.  In a completed held-out E04 takeover it made 706 Qwen
requests, reused 1,579 cached actions, called PPO zero times, and had zero
service fallbacks, but collapsed to all-STRAIGHT and scored 38.636 versus the
frozen PPO reference 95.455.  Do not promote this adapter.  Increase
behavior-cloning coverage and add PPO-labelled DAgger states before considering
GRPO or recursive knowledge updates.

## Soft PPO policy distillation

`ppo_teacher.py` loads the exact immutable V12-R3 checkpoint and exposes its
three action logits, probabilities, value estimate, and deterministic action.
On this host with one CPU thread and 5,000 real states, the complete PPO
`act` path averages 1.620 ms (P95 1.661 ms); actor-only inference averages
0.662 ms.  The benchmark artifact is
`results/qwen_shadow_multimap_ppo_20261107/ppo_latency_cpu1.json`.

H=1 soft labels combine successful PPO states with PPO relabels for states
visited by the failed Qwen takeover.  E04 becomes DAgger adaptation data and
is removed from evaluation; M01/M02 remain untouched:

```bash
releases/merged_hp_seed2_20261101/.venv/bin/python \
  -m research.qwen_shadow.build_soft_distill_data \
  --source-data-root runtime/qwen3-4b/data/motion_chunk_h4_em_v1_20261107 \
  --dagger-root results/qwen_chunk_h4_e04_native_v2_20261107/qwen_chunk_override_inputs \
  --dagger-map E04 \
  --output-root runtime/qwen3-4b/data/motion_soft_h1_dagger_e04_v1_20261107
```

`train_soft_distill_lora.py` minimizes temperature-scaled KL over the three
legal action tokens.  Its hard-label cross entropy is diagnostic only and has
zero training weight.  With 4,000 training samples it reached 85.0% PPO-action
agreement and KL 0.107 on E03; on sampled held-out M01/M02 it reached 85.4%
agreement and KL 0.128 without action collapse.

The H=4 extension uses the PPO soft distribution at every teacher-trajectory
position, while future observations remain target-only.  Starting from the
H=1 adapter is important.  Equal position weights reduced first-action and
autoregressive quality and was rejected.  The accepted offline candidate uses
four-times weight on the first position and a lower learning rate.  On sampled
held-out M01/M02 its autoregressive position accuracy is
84.5/82.4/76.2/70.9%, exact chunk accuracy is 63.8%, and mirror consistency is
85.8%.  These are offline teacher metrics, not native score evidence.

The first full M01 native takeover rejects this candidate for promotion.  Both
matched branches reached the 3,000-step limit with no Qwen service fallback
and zero PPO calls.  Across 243,883 Motion decisions, 2,504 were fresh Qwen
requests, 4,079 reused chunk actions, and 237,300 were forced by one-hot legal
masks.  Mean request latency was 283.2 ms and mean executed chunk length was
2.63: about 107.7 ms per non-forced Qwen action, still 66.5 times the complete
PPO `act` latency.  Because 97.3% of calls had a one-hot legal mask and bypassed
Qwen, summed request time amortizes to 2.91 ms over all Motion decisions; that
is not equivalent to matching PPO latency.  M01 branch wall times increased
from 2,661/2,695 s under PPO to 3,450/3,393 s under Qwen.  The two scores were
65.217 and 68.116, versus 100/100 for the frozen PPO reference.  Chunk caching
works as implemented, but offline action agreement does not preserve
long-horizon return.

The frozen evaluator recorded this run as failed because it compares two
equivalent score calculations with exact float equality; the M01 `merged_hp`
values differ by only 1.42e-14.  Do not edit the frozen evaluator or relabel its
record.  The experimental recovery audit reopens the sealed archive, verifies
every member hash, reruns all branch validation, permits only a 1e-12 score
tolerance, and writes a separate manifest:

```bash
PYTHONPATH=. python -m research.qwen_shadow.audit_native_result \
  --failure results/qwen_soft_h4_m01_native_v2_20261108/M01_failed.json \
  --archive results/qwen_soft_h4_m01_native_v2_20261108/archives/M01_failed.tar.gz \
  --trace-root results/qwen_soft_h4_m01_native_v2_20261108/qwen_chunk_override_inputs/M01 \
  --baseline results/qwen_shadow_multimap_ppo_20261107/M01.json \
  --adapter-manifest runtime/qwen3-4b/adapters/motion_soft_h4_dagger_e04_weighted_v2_20261107/manifest.json \
  --output results/qwen_soft_h4_m01_native_v2_20261108/qwen_chunk_override_manifest.json
```

The next training iteration should target rollout-state mismatch rather than
start GRPO immediately: collect Qwen-visited M01 states, query the frozen PPO
soft policy on those states, retrain with first-action emphasis, and require a
native development-map recovery before spending another held-out map.

## Experimental rule-controlled native diagnostic

`run_rule_container.sh` replaces only the frozen motion policy's
`select_action` result with the executable knowledge action while preserving
the native action mask, target/goal plumbing, upper strategy, and HP branches.
This intentionally invalidates the formal frozen-release claim and writes a
separate `rule_override_manifest.json`:

```bash
research/qwen_shadow/scripts/run_rule_container.sh \
  --out /home/ubuntu/yunpan/contest-cz/results/qwen_rule_e01 \
  --ram /dev/shm/qwen_rule_e01 --workers 2 --maps E01
```

