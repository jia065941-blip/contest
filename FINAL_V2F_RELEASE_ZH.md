# Final分支：competition-ultra V2F

本分支以V2F完全替换旧V2B发布。仿真仍为最新版`competition-ultra`；旧版`competition-final`及其成绩不作为当前规则证据。

## 发布内容

- 官方ultra引擎、20张正式地图、公开接口及CZ上层/PPO底层。
- J4.3.1 L搜索—打击框架：轨迹覆盖补洞、生命周期切换、首次主波优先和二击债务。
- V2A–V2E累积改动：700步阶段软排序、三维覆盖修复、有效承诺选择、20步接近确认、E/M前沿部署压缩和组件容量预留。
- V2F：仅释放被20步己方轨迹证据判为`no_effective_approach`且仍绑定旧目标的L；历史派发账本和二击债务保持不变，单位恢复原搜索航线。
- `results/j431_l_phase_v2f_em_seed2_20261129/`：seed2 E/M 12图完整归因、轨迹和策略审计，不含重复的`frozen_workspace/`。
- `results/j431_l_phase_v2f_em_5seed_20261129/`：seed 0–4共60局汇总。
- `results/L_SEARCH_WEEKLY_REPORT_20261130.md`：L搜索迭代、证据边界和后续方向。

其余四个seed的逐步轨迹与大型审计文件未重复提交；可使用随仓库提供的脚本重跑。五seed汇总不是用单seed外推得到，而是来自本地60/60完整对局。

## 当前结果

V2F E/M 12图×5 seed完成60/60、失败0：

- 总均分：92.8749；五个seed的12图均分范围为91.7929–94.3099。
- 暗巢发现：695/750（92.67%）。
- 暗巢摧毁：668/750（89.07%）。
- 发现后摧毁：668/695（96.12%）。
- V2F无效承诺释放实际触发69次。

当前主要缺口是55个暗巢未发现；另有27个已发现但未摧毁。总分还包含H/M目标线，不能将M04等低分全部归因于L。

## 校验

```bash
python -B tools/verify_ultra_contract.py
python -B tools/test_ultra_adapter.py
python -B -m py_compile \
  user_agents/cz_ppo/policy.py \
  user_agents/cz_ppo/l_search/strike_conversion.py \
  tools/run_ultra_matrix.py \
  tools/aggregate_ultra_multiseed.py
```

`verify_ultra_contract.py`应确认411个官方文件与原始ZIP一致。真实全仿真需要CPython 3.11兼容原生库；Docker脚本会构建所需运行环境。

## 复现V2F E/M 12图×5 seed

需要Docker，输出目录必须不存在：

```bash
bash tools/run_v2f_em12_5seed_docker.sh results/reproduced_v2f_em_5seed
```

脚本构建一次镜像，随后以每seed 2个worker并行运行seed 0–4；全部结束后生成`aggregate/status.json`和`aggregate/REPORT_ZH.md`。每个seed目录保存逐图`attribution.json`、`cz_adapter_audit.json`、`l_search_shadow.jsonl.gz`、状态、协议及分数。

官方引擎保留对象内存地址作为同时间事件排序键，因此相同seed、不同进程仍可能出现轨迹和得分漂移。复现时应核对60局完成情况、分图分布和暗巢指标，不要求逐图分数逐字一致。

## 证据边界

- V2F五seed结果证明的是当前版本的绝对表现；V2E只有seed2完整评估，尚不能形成V2F相对V2E的五seed因果结论。
- V2C/V2D只有三图开发验证，不与12图或五seed均分混合。
- 归因器读取全态仅用于赛后统计，不反馈策略决策。
