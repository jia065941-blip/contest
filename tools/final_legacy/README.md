# final 历史评估脚本

此目录保留 final 的历史实验脚本供参考；其旧版基线、路径、报告文件名不适用于新版比赛，不作为 ultra 运行入口。

新版单图入口：`tools/run_cz_ultra.py`。
新版20图入口：`tools/run_ultra_matrix.py`。
容器单图启动：`bash tools/run_ultra.sh --map E01 --seed 2 --steps 600 --out results/my_smoke`。

新版使用 evaluation.json；不导入旧版历史分数进行可比性判断。
