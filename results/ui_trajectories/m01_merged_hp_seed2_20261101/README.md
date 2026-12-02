# CZ M01 UI trajectory

- Scenario: `launch20/medium/M01`
- Seed: `2`
- Blue policy: `b0_fixed_ratio_random`, interceptor ratio `2`
- Red release: `merged_hp_seed2_20261101`
- Result: `100.0`, `3000` steps, `time_limit`
- Primary UI trajectory: `merged_hp.trajectory.jsonl.gz`
- Matched control trajectory: `merged.trajectory.jsonl.gz`

The primary file uses `competition-ui-trajectory-v1`. It contains one metadata
record, one area record, and 3001 continuous frame records for steps 0 through
3000. Gzip integrity and frame continuity were checked after the run.

Generate the approved M01 dual-view video with the existing UI image:

```bash
docker run --rm --entrypoint python3 \
  -v /home/ubuntu/yunpan/competition-UI:/work \
  -v /home/ubuntu/yunpan/contest-cz:/data \
  -w /work competition-ui-video:20261030 \
  tools/render_m01_urban_dual_video.py \
  --trajectory /data/results/ui_trajectories/m01_merged_hp_seed2_20261101/merged_hp.trajectory.jsonl.gz \
  --output /work/photo3/CZ_M01_merged_hp_seed2.mp4
```

SHA-256:

- `merged_hp.trajectory.jsonl.gz`: `e891b8d4be3a8a201071a6121ac8f781a777668e619bb6932f515effc262d820`
- `merged.trajectory.jsonl.gz`: `6c9accc8e892432e1acbbbd79d50e0de9d55ca68e6c563de9850a5bdf543c226`

Generated videos:

- `/home/ubuntu/yunpan/competition-UI/photo3/CZ_M01_merged_hp_seed2.mp4`
  (`cb88b51ca7ef2182da98bf4b4e154a0e8a8bcc45c8c3142b489479dd73e294ff`)
- `/home/ubuntu/yunpan/competition-UI/photo3/CZ_M01_merged_seed2_control.mp4`
  (`da84b57decad3178636f547861059484cd93964158d9891aac5eddeefc75b50d`)

Both videos are H.264, 1920x1080, 30 fps, 3001 frames, and 100.033 seconds.
