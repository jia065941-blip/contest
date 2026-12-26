# J21 决策树与技能复现

本目录可以独立运行。默认使用冻结的 DeepSeek 开局结果、A00～A23 开局库、V2F 执行器、V12-R3 PPO 与 mission_v12，以及 J1～J21 选定的规则。无需 API 密钥或原训练服务器。

## 安装与验证

使用 Linux x86_64、带共享库 libpython3.11.so.1.0 的 CPython 3.11 和 CPU 版 PyTorch。原环境为 Python 3.11.17、torch 2.14.0+cpu。请在仓库的 J21 目录执行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
sha256sum -c SHA256SUMS --quiet
python run.py --check
```

检查会加载原生 SDK、策略入口、PPO 权重和战略树，使用公开部署观测逐个核对 20 图 × 5 种子的开局请求摘要及选择，最后重算历史表均分。检查过程不运行对局。

## 运行

```bash
python run.py --map H07 --seed 2 --out runs/single
python run.py --all --out runs/full
```

第二条命令顺序运行 seed1～5 的 E01～E06、M01～M06、H01～H08。每局使用独立进程，结果保存在输出目录内的 seed编号_地图/score.json。已有同名对局目录会终止运行，请为新批次选择新目录。启动器使用 flags.json 固定运行开关，直接调用底层策略会绕过开局选择和部分开关。

## 规则入口

- [开局经验](opening/experience.md)与[匿名特征](opening/selector.py)生成开局请求。[入口](agent.py)按完整请求的 SHA-256 匹配冻结答案。19 种不同请求覆盖 20 张已知图，未命中会明确报错。无需联网，未内置未知地图的在线选择服务。
- [开局适配](opening/policy.py)连接两套方案库。[主策略](user_agents/cz_ppo/policy.py)负责调用实际生效的规则。
- [战略收益树](vendor/cz_release/app/skills/merged_policy.py)、[HP 树](vendor/cz_release/app/skills/hp_tree/decision_tree.py)、[搜索与打击](user_agents/cz_ppo/l_search)、[PPO 权重](vendor/cz_release/app/r3/model.pt)。
- [J19 哨位重分配](user_agents/cz_ppo/j19_balance.py)、[J20 副搜交错](user_agents/cz_ppo/j20_path.py)、[J20 最近母巢编队前推](user_agents/cz_ppo/j20_front.py)、[J21 卫星时机](user_agents/cz_ppo/j21_window.py)。仅在副搜交错改变任务时启用 20_keep，计划推迟 20 秒，保留原派遣。候选函数中的其他模式没有启用。

## 复现范围

随附运行环境来自 contest final 的 b67e09d 与 pku 的 a2863cb，保留本地评估使用的运行优化和官方调度。请勿与根目录的旧版运行入口混用。

[历史逐局成绩](reference/scores.csv)的均分为 **93.853966**，其中 H07 五组来自同内存配对，其余 95 条复用 J20 记录。独立启动的模拟会重新分配对象地址，等时事件的执行顺序可能变化。实跑分数可能不同，新进程间的差值不能用作同内存技能增益。历史实验编号和摘要仅供溯源，本包不包含大体积轨迹、原始实验目录或训练流程。

[分图成绩](reference/maps.md) · [选择和反例说明](reference/J21.md)
