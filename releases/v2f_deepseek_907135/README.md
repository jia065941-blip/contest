# V2F 与 DeepSeek 开局经验

本发行包固定已评估的 V2F 运行环境、V12-R3 PPO checkpoint、A00～A23 开局库和 DeepSeek 经验。仿真基于 `b67e09d1`，包含通信分组、观测复制和推理路径优化。运行时保留原发布的步进、调度、动作规则和评分。模型与环境在 `runtime.tar.gz`，源码差异在 `runtime_optimizations.patch`，校验值在 `manifest.json`。

[当前开局经验](transfers/v2f_deepseek_opening_20261201/experience.md)由 DeepSeek 根据固定功能分箱编写。运行时每局只提交匿名、合法的部署特征，并执行返回的 A00～A23 方案。

## 成绩

5 个种子各 20 张地图，100 个同内存组共 2,600 局通过校验。DeepSeek 的 20 次独立选择全部命中本批地图五种子均分并列第一的方案。历史成绩矩阵回放均分 **90.7135**，V2F 默认开局 **85.8862**，配对差值 **+4.8272**。留一地图重训诊断为 7/20、88.7734 分。以上是开发图回放与诊断，适用范围见[选择报告](reference/selection_report.json)和[配对矩阵](reference/matrix_summary.json)。

## 复现入口

使用 Linux x86-64 和 Python 3.11。V12-R3 使用 CPU Torch。依赖安装后，可先校验运行包及比赛 SDK 入口。

```bash
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py --verify
```

启动一局时，用环境变量 `DEEPSEEK_API_KEY` 提供凭据。每局会调用一次 DeepSeek，并在指定输出目录保存该局的 API 审计和仿真评分。

```bash
python run.py --map E01 --seed 2 --output ./runs/e01-seed2
```
