# competition-ultra 迁移与运行

工作区基于 `../competition-platform-env-pku.zip`。`competition-final` 保持原样。
引擎、模型动态库、20张地图、蓝方策略、主入口和公共Agent接口以ZIP原文件为准。
执行 `python3 tools/verify_ultra_contract.py` 核对411个官方文件及20图清单；输出 `results/migration/official_contract.json`。

## 策略与模型

- `user_agents/cz_ppo/`：从final迁入的CZ上层和L搜索/打击代码。
- `vendor/cz_release/app/`、`opening/`：迁入冻结初始方案、AB/HP规则树、先验和PPO推理依赖。
- `vendor/cz_release/app/r3/model.pt`：V12-R3模型，SHA256 `2338b69fd5bb39c617d5a3fbee7c6c68e96cfe7c75faaf4dac70ade1f6358140`，与final使用的模型相同。
- 默认延续最新J4.3.1：gap repair、strike conversion、V5搜索、边界生命周期及二击债务规则。H/M/L底层仍为PPO。
- 单位数量直接取部署观测；新版E/M/H图L数量分别65/98/164。H/M配置3000m、L配置2000m，运行时使用实际观测高度。
- 仍使用final已有的按地图选择冻结初始方案及坐标适配；没有新增在线DS选择，也不宣称适用于匿名未知地图。

## 新版接口

观测由新版AgentManager提供局部字典快照，适配器兼容`detected_step`及本机缺省`isVisible`。
公开动作仍为1/2/3，所有动作交由新版官方校验器执行。保留新版卫星80步半开窗口、单位推力参数、单目标自爆虫伤害、100m三维伤害距离和对象地址排序。
`tools/run_cz_ultra.py`使用官方Simulator初始化及TrainingEnv.step，外围增加只读归因、进度和诊断步数限制。
它不修改场景3000步时限；smoke结束标记为`smoke_limit`，不可当作完整比赛成绩。
结果文件采用新版`evaluation.json`；完整归因、合法L轨迹和CZ模型/动作审计分别为`attribution.json`、`l_search_shadow.jsonl.gz`、`cz_adapter_audit.json`。

## 本机启动

```bash
cd /home/ubuntu/yunpan/competition-ultra
bash tools/run_ultra.sh --map E01 --seed 2 --steps 600 --out results/my_smoke
# 不带 --steps 即运行完整对局，输出目录必须是新目录
bash tools/run_ultra.sh --map E01 --seed 2 --out results/e01_full
```

启动器复用云盘上的已安装Python依赖环境：`../contest-cz/releases/merged_hp_seed2_20261101/.venv`。
原生模型需要CPython3.11及较新glibc，因此使用本机已有`python:3.11-slim-trixie`镜像；容器不联网，输出写云盘。
策略代码、冻结方案和PPO模型已经独立复制到ultra；Python运行环境暂为共享依赖，可用`CZ_RUNTIME_RELEASE`指定兼容运行环境根目录。
`.runtime-deps/yaml`已复制到ultra，解决共享venv不包含PyYAML的问题。

在同样的容器运行环境中，可执行 `python -B tools/run_ultra_matrix.py --out results/all20_seed2 --seed 2` 顺序跑20图。
`tools/final_legacy/`保留历史评估脚本，只供参考；它们引用旧基线，不是新版运行入口。
归因器读取全态仅用于评估，不向策略反馈。

## 验证

2026-11-26验证完成，汇总见 `results/migration/smoke_summary.json`。
E01 seed2真实推进600步正常退出（容器ExitCode=0）：Motion 50,908次，合法动作101,817行，26条伤害记录；H/M/L非零机动分别479/1568/202次。
600步部分得分86.3636，仅作为攻击链路已发生的证据。M01/H01各5步正常结束，验证了三档部署规模。
所有正式场景仍为1000ms步长、3000步时限，smoke没有缩短或改写官方场景。

- `results/migration/adapter_tests.json`：63项适配及L规则测试通过。
- `results/migration/official_contract.json`：411个官方文件逐字节一致，20图数量/配置校验通过。
- `results/smoke_e01_seed2/runtime_status.json`：E01 seed2，600步真实smoke及运行状态。
- `results/smoke_h01_seed2_r2/runtime_status.json`：H01 seed2，5步部署/推理smoke及运行状态。首轮H smoke因原生模型输出目录属主不匹配退出134；已修正目录权限，启动脚本固定使用工作区用户UID/GID。
- `results/smoke_m01_seed2/runtime_status.json`：M01 seed2，5步部署/推理smoke及运行状态。

原生模型和L库存已经变化，旧版成绩不作为本版策略性能证据。烟雾测试只验证链路接通，不证明PPO在新版上的效果等价。
