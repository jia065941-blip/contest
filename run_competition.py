"""仿真程序启动入口。"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import math
import yaml
from simulator import Simulator


def load_config(path: str | Path) -> dict:
    """读取公开运行配置，校验输入文件并统一解析相对路径。"""
    # 读取配置：展开用户目录并定位 YAML 文件，使用 safe_load 解析配置数据。
    path = Path(path).expanduser().resolve()
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML configuration: {error}") from error

    # 检查公开字段：根节点必须是映射；除可选 seed 外，其余字段必填，不接受额外内部参数。
    required = {"agent", "scenario", "blue_mode", "render_mode", "output_dir", "logging"}
    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must be a mapping")
    missing, unknown = required - config.keys(), config.keys() - required - {"seed"}
    if missing or unknown:
        raise ValueError(f"Configuration fields: missing={sorted(missing)}, unknown={sorted(map(str, unknown))}")

    # 校验基本选项：名称和路径使用非空字符串，渲染模式必须在支持范围内。
    for name in required - {"logging"}:
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    if config["render_mode"] not in {"human", "none"}:
        raise ValueError("render_mode must be human or none")

    # 解析输入文件：场景使用 JSON，双方策略使用 Python，均以 YAML 目录为基准。
    # 此处只检查文件路径，不读取场景内容、不导入或执行策略代码。
    for name, suffix in (("scenario", ".json"), ("blue_mode", ".py"), ("agent", ".py")):
        source = Path(config[name]).expanduser()
        source = (path.parent / source).resolve()
        if source.suffix.lower() != suffix:
            raise ValueError(f"{name} must reference a {suffix} file")
        if not source.is_file():
            raise ValueError(f"{name} must reference an existing file: {source}")
        config[name] = source

    # 校验随机种子：省略时保留 None，首次运行时生成；显式提供时必须是范围内的整数。
    # 使用 type 判断，避免将 Python 中属于 int 子类的布尔值误当作种子。
    config.setdefault("seed", None)
    if config["seed"] is not None and (type(config["seed"]) is not int or not 0 <= config["seed"] <= 2 ** 32 - 1):
        raise ValueError("seed must be null or an integer from 0 through 4294967295")

    # 校验输出配置：日志开关和示例评估开关使用布尔值，态势记录间隔使用正整数。
    # 该间隔只控制文件记录频率，不改变仿真步长或智能体的观测、决策频率。
    log = config["logging"]
    required_log = {"enabled", "state_interval_steps", "events", "actions"}
    if (not isinstance(log, dict) or not required_log <= log.keys()
            or log.keys() - required_log - {"evaluation"}):
        raise ValueError(
            "logging requires enabled, state_interval_steps, events and actions; evaluation is optional")
    log.setdefault("evaluation", False)
    if any(type(log[name]) is not bool for name in ("enabled", "events", "actions", "evaluation")):
        raise ValueError("logging.enabled, events, actions and evaluation must be booleans")
    if type(log["state_interval_steps"]) is not int or log["state_interval_steps"] <= 0:
        raise ValueError("logging.state_interval_steps must be a positive integer")

    # 处理输出目录：相对路径以 YAML 所在目录为基准，不受启动程序时的工作目录影响。
    output = Path(config["output_dir"]).expanduser()
    config["output_dir"] = (path.parent / output).resolve()
    return config

def path_validator(path: str | Path)->Path:
    if not os.path.isfile(path):
        raise argparse.ArgumentTypeError(f"文件不存在: {path}")
    return Path(path)

def get_test_run_info():

    blue_defense = [
        "blue_defense/policies/b0_fixed_ratio_random.py",
    ]

    scenarios = [
        "scenarios/E01.json",
    ]

    repeat = 1
    return blue_defense, scenarios, repeat

def get_preliminary_run_info():

    blue_defense = [
        "blue_defense/policies/b0_fixed_ratio_random.py",
        "blue_defense/policies/b1_nearest_interceptor.py",
        "blue_defense/policies/b2_threat_priority.py",
        "blue_defense/policies/b3_min_cost_assignment.py",
        "blue_defense/policies/b4_joint_timing_assignment.py",
        "blue_defense/policies/b5_successive_depth_coordination.py",
        "blue_defense/policies/b6_mixed_fire_coordination.py",
        "blue_defense/policies/b7_planned_nearest.py",
        "blue_defense/policies/b8_threat_multi_wave.py",
        "blue_defense/policies/b9_min_cost_planned_multi_wave.py"
    ]

    scenarios = [
        "scenarios/E01.json",
        "scenarios/E02.json",
        "scenarios/E03.json",
        "scenarios/E04.json",
        "scenarios/M01.json",
        "scenarios/M02.json",
        "scenarios/M03.json",
        "scenarios/M04.json",
        "scenarios/H01.json",
        "scenarios/H02.json",
        "scenarios/H03.json",
        "scenarios/H04.json"
    ]

    repeat = 3
    return blue_defense, scenarios, repeat

def run_competition(config:dict):
    """
    初赛
    :param config:
    :return:
    """

    blue_defense, scenarios, repeat = get_preliminary_run_info()

    results = []
    errors = []

    task_count = len(blue_defense) * len(scenarios) * repeat
    current_task = 0

    for blue_defense_file in blue_defense:
        for scenario_file in scenarios:
            for i in range(repeat):
                current_task += 1

                defense_path = Path(blue_defense_file)
                scenario_path = Path(scenario_file)
                blue_name = defense_path.stem
                scenario_name = scenario_path.stem
                output = Path(f"results/runs/{scenario_name}-{blue_name}-{i}")

                config["blue_mode"] = defense_path
                config["scenario"] = scenario_path
                config["output_dir"] = output

                try:
                    result = Simulator(config).run()

                    if result is None:
                        raise Exception("仿真未正确输出结果")

                    results.append(result)
                    if "time" in result:
                        print(f"【{current_task}/{task_count}】{scenario_name}-{blue_name}-{i} 完成，耗时 {result['time']:.2f} 秒")
                except Exception as error:
                    print(str(error))
                    errors.append({
                        "blue_defense": blue_defense_file,
                        "scenario": scenario_file,
                        "error": str(error)
                    })

    return results, errors

def score_competition(results: list[dict], errors: list[dict]):
    """
    评分
    :param results:
    :param errors:
    :return:
    """

    """
    总分：每一轮场景的得分
    任务完成度：摧毁的虫族数量占虫族总数的百分比
    存活率：人族剩余存活数量占人族总数的百分比
    时间效率：当前时间步占总时间步（3000）的百分比
    
    所有数据取多轮场景的平均值
    """

    print(f"完成 {len(results)} 局，失败 {len(errors)} 局")
    if not results:
        return

    total_score_arr = []
    task_completion_arr = []
    survival_rate_arr = []
    time_efficiency_arr = []
    time_arr = []

    for r in results:
        total_score_arr.append(r["score"]["score"])
        task_completion_arr.append(r["blue"]["destroyed"] * 100.0 / r["blue"]["entities_total"])
        survival_rate_arr.append(r["red"]["alive"] * 100.0 / r["red"]["platforms_total"])
        time_efficiency_arr.append(r["steps_executed"] * 100.0 / 3000.0)
        time_arr.append(r["time"])

    length = len(results)
    total_score = sum(total_score_arr)/length
    task_completion = sum(task_completion_arr)/length
    survival_rate = sum(survival_rate_arr)/length
    time_efficiency = sum(time_efficiency_arr)/length
    time_avg = sum(time_arr)/length

    print("")
    print("总分\t\t任务完成度\t存活率\t时间效率\t平均用时")
    print(f"{total_score:.2f}\t{task_completion:.2f}\t\t{survival_rate:.2f}\t{time_efficiency:.2f}\t{time_avg:.2f}")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Competition simulation")
    parser.add_argument("--config", type=path_validator, default=Path(__file__).with_name("run_competition_config.yaml"), help="Run configuration YAML file")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    config["timeout"] = 10*60 # 超时时间 10分钟

    # 运行
    results, errors = run_competition(config)
    score_competition(results, errors)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
