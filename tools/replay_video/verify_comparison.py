import argparse
import math
from pathlib import Path

import numpy as np
from compare_video import PairTimeline, stats
from replay_tool.log_input import load


def main():
    parser = argparse.ArgumentParser(description='使用真实四局日志核验双屏时间、计分与输入不变性')
    parser.add_argument('logs', type=Path, nargs=4, help='依次为第一回合a/b、第二回合a/b')
    args = parser.parse_args()
    data = [load(path) for path in args.logs]
    for start in (0, 2):
        pair = data[start:start+2]
        timeline = PairTimeline(pair)
        assert np.all(np.diff(timeline.video) > 0)
        assert timeline.simulation_time(0) == 0
        assert timeline.simulation_time(.05) > 0
        assert timeline.simulation_time(40) == max(d[1][-1] for d in pair)
        if timeline.fast_start < timeline.sim[-1]:
            assert math.isclose(timeline.video_time(timeline.sim[-1]) - timeline.video_time(timeline.fast_start), 1.5)
        for match in pair:
            before = match[2].copy()
            assert math.isclose(stats(match, math.inf)[0], match[5]['score'], abs_tol=1e-8)
            assert stats(match, 0)[0] == 0
            assert np.array_equal(before, match[2])
    print('真实四局日志：时间映射、1.5秒尾段、独立计分、输入不变性均通过')


if __name__ == '__main__':
    main()
