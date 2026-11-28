# Final 分支：competition-ultra V2B

本分支已完全替换旧版 `competition-final` 仿真。旧版仿真及其成绩不再作为当前规则证据。

## 发布内容

- 最新 `competition-ultra` 仿真、20张正式地图和公开接口。
- `user_agents/cz_ppo/`：CZ上层、PPO底层、J4.3.1及L搜索/打击策略。
- `vendor/cz_release/`：运行所需的冻结方案、规则和PPO模型接口。
- V2B：V2A软阶段排序，加合法己方三维轨迹覆盖补洞。
- `results/j431_l_phase_v2b_em_seed2_20261128/`：E/M 12图完整结果、归因、L轨迹、状态与协议；为避免重复，未提交其中的 `frozen_workspace/`，顶层源码即本次发布快照。

远端旧 `final` 提交为 `262b1ae`。该提交对应旧仿真，仅用于来源追溯，不应与本版成绩混用。

## 校验

```bash
python -B tools/verify_ultra_contract.py
python -B tools/test_ultra_adapter.py
```

预期结果：411个官方文件未改动，83项CZ/L适配回归测试通过。

## 复现V2B E/M 12图

需要Docker。脚本构建基于CPython 3.11和Debian trixie的运行环境，并重新执行750步smoke及12张完整地图：

```bash
bash tools/run_v2b_em12_docker.sh results/reproduced_v2b_em_seed2
```

输出目录必须不存在。运行状态持续写入 `status.json`；完成后生成 `summary.json`、`REPORT_ZH.md`，每图保存 `attribution.json`、`cz_adapter_audit.json`、`l_search_shadow.jsonl.gz` 和原生结果。

官方引擎保留对象内存地址作为同时间事件排序键，因此相同seed、不同进程仍可能产生轨迹和得分漂移。复现应核对协议、完成局数和统计分布，不能要求逐图分数逐字一致。

## 当前证据边界

V2B seed2 E/M 12图均分为92.1388，暗巢发现140/150、摧毁122/150。V2B提高了发现率，但未提高最终暗巢摧毁数，当前不作为优于J4.3.1的晋级结论。详见结果目录中的 `REPORT_ZH.md`。
