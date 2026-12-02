# Qwen H=1 outcome-aware SFT round (2026-11-08)

## Decision

No candidate from this round is admitted for online deployment. The service
continues to use `motion_soft_h1_dagger_e04_v1_20261107`.

Before training, the H=1 runtime contract was corrected to use the adapter's
trained `chunk_prompt(1)`, `CURRENT_ALLOWED`, and `ACT:` prefix through
`/v1/motion/chunk`. The mission recovery gate remains enabled independently
of the PPO teacher checkpoint metadata.

## Data

- Broad candidate: 2,000 prior multi-map rehearsal rows plus 3,000 E01 hard
  originals and their exact mirrors (8,000 rows total).
- Conservative candidate: 2,000 prior multi-map rehearsal rows plus 1,000
  pre-intercept/pre-self-destruct originals and their mirrors (4,000 rows).
- Frozen PPO teacher SHA-256:
  `2338b69fd5bb39c617d5a3fbee7c6c68e96cfe7c75faaf4dac70ade1f6358140`.
- E01 is adaptation data, not held-out evidence. E03 remains the unchanged
  cross-map validation split. A 1,000-row E01 diagnostic set excludes all
  conservative-candidate training state hashes.

## Results

| Candidate | E03 action agreement | E03 KL | E03 mirror |
|---|---:|---:|---:|
| Original adapter, seed 20261108 sample | 83.4% | 0.110 | 87.8% |
| Broad continued SFT | 78.1% | 0.133 | 74.6% |
| Original adapter, seed 20261109 sample | 85.1% | 0.111 | 88.0% |
| Conservative continued SFT | 83.7% | 0.105 | 81.6% |
| 25% interpolated update | 83.1% | 0.104 | 88.2% |
| 50% interpolated update | 83.2% | 0.101 | 87.4% |
| 75% interpolated update | 82.6% | 0.100 | 85.6% |

| Candidate | E01 diagnostic agreement | E01 KL | E01 mirror |
|---|---:|---:|---:|
| Original adapter | 44.1% | 0.205 | 50.6% |
| 25% interpolated update | 43.1% | 0.179 | 47.0% |
| 50% interpolated update | 43.3% | 0.156 | 50.8% |
| 75% interpolated update | 43.8% | 0.138 | 54.8% |

Continued training and interpolation improve teacher-distribution KL but do
not improve argmax teacher-action agreement on unseen E01 hard states. Larger
updates also damage cross-map action and mirror consistency. These candidates
therefore do not justify a fresh native takeover run.

## Next SFT candidate

Train from the immutable base model rather than continuing the current LoRA.
Use a balanced multi-map corpus with at least 40-50% prior-map rehearsal,
pre-intercept and pre-self-destruct hard windows, exact mirrors, and threat-set
permutation augmentation. Add a deterministic legal-observation risk summary
(urgent count, primary threat, bearing, time-to-CPA, CPA distance) to both the
training and deployment prompt. Preserve E03 and M01/M02 as untouched gates.

SFT remains imitation of the frozen PPO teacher. Improving beyond PPO requires
subsequent simulator-grounded optimization (for example GRPO) with the mission
gate frozen and rewards for interception avoidance, target progress, timely
arrival, and recovery without self-destruction.
