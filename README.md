# J41 决策树与技能

该目录是独立的 Linux 运行包。策略使用冻结的 DeepSeek 开局选择、A00～A23 开局方案、V2F 任务执行、战略收益树、HP 规则、V12-R3 PPO、mission_v12 和当前技能。无需 API 密钥或其他版本的项目。

## 安装

使用 Linux x86_64、CPython 3.11 及共享库 libpython3.11.so.1.0。在仓库根目录执行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
sha256sum -c SHA256SUMS --quiet
python run.py --check
```

检查会加载仿真接口、PPO 和决策树，核对 20 图、5 种子对应的 100 个冻结开局并读取[成绩表](reference/scores.csv)。已知图的开发记录等权均分为 **97.282213**，其中 5 格按互斥触发组汇总各自的同内存复核，其他 95 格沿用未变策略的历史记录。5 对同内存复核为 4 升、1 平、0 降，平均提高 1.0000 分，折算全表提高 0.0500 分。这份成绩来自开发集筛选，未另做 100 局独立复测。官方同刻调度依赖运行时地址，独立重跑的成绩可能不同。

## 运行

```bash
python run.py --map H07 --seed 2 --out runs/single
python run.py --all --out runs/full
```

单局或按顺序运行全部 100 局，输出写入各自的 `seed编号_地图/score.json`。重复运行时指定新的输出目录。

## 代码入口

- [开局选择](agent.py)根据合法观测和[经验文档](opening/experience.md)生成完整请求，用其摘要匹配冻结选择。遇到未知请求会报错。该包仅支持已有请求覆盖的开局。
- [主策略](user_agents/cz_ppo/policy.py)在部署、分组和执行阶段调用技能。[战略树](vendor/cz_release/app/skills/merged_tree.json)与 [HP 树](vendor/cz_release/app/skills/hp_tree/decision_tree.py)决定战略选择与 H、M 协作。
- [后排错列](user_agents/cz_ppo/j33_relief.py)在守道前移和前排错列同时生效时调整后排搜索。在各航带内，排除卫星主备和守道员，保留前两名清道夫。第三名及后续清道夫保留原纵深，交替向两侧横移 0.47 个航带宽并同步首航点。
- [前沿补位与交叉支援](user_agents/cz_ppo/j34_range.py)根据既有搜索分工补齐前沿空带、分流同带第三名清道夫，或派两名突击者交叉支援无援哨位。
- [J35 决策树](user_agents/cz_ppo/j35_wind.py)按孤哨编队选择远翼双人搜索，或中央双人搜索、复见补派与远端母巢增援。五种子同内存复核中，远翼组平均提高 1.4 分，中央组提高 2.6 分。单独增派毁灭者的必要性尚未证实。
- [J36 决策树](user_agents/cz_ppo/j36_span.py)按原任务编队选择三人搜索、宽间隔双人搜索或侧翼双人前移，复见时补派，稀疏航带在中段增加首波人数。
- [J37 决策树](user_agents/cz_ppo/j37_wave0.py)将同侧密集编队中预计最晚抵达的突击者移至母巢另一侧进场，保留原目标与搜索任务。
- [三人前移搜索](user_agents/cz_ppo/j38_wave0.py)稀疏航带前沿搜索编队，增加卫星联络窗口，按距离与航向安排暗巢首波。
- [三人错列与哨位交叉进场](user_agents/cz_ppo/j39_wave0.py)哨位交叉进场，近区交叉编队前沿搜索编队。
- [后排续接与先头延后](user_agents/cz_ppo/j40_wave0.py)先头毁灭者延后，后排清道夫续接搜索。
- [J41 决策树](user_agents/cz_ppo/j41_wave0.py)保留原搜索队形，按预计到达时间安排暗巢首波。
- [清道夫错列搜索](user_agents/cz_ppo/j32_pass.py)在已有近端支援和编队搜索时选择反向错列，在后排守道者已前移时只横向错列。每带取两名清道夫，保留卫星主备和守道者。
- [部署和支援时机](user_agents/cz_ppo/j31_routes.py)与[执行函数](user_agents/cz_ppo/j31_horizon.py)按公开计划选择突击者抵达前的卫星支援、母巢和邻近哨位各一名毁灭者错峰出发，或前移后排守道清道夫。首个支援窗口内预计已有至少三座母巢迎来突击者时保留原守道部署。
- [清道夫搜索与转攻](user_agents/cz_ppo/l_search/)及其余按阶段命名的模块均由当前运行链路使用。运行请使用根目录的 `run.py`，以加载固定参数和开局选择。
