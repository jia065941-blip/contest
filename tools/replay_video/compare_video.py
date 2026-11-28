import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from replay_tool.log_input import load
from replay_tool.video import ReplayPainter, FFMPEG, PROCESS_FLAGS, pygame as pg
from replay_tool.icons import Icons
from replay_tool.rules import NAMES

COLORS = ((199, 207, 219), (56, 189, 248))
RED_NAMES = ('红方策略a', '红方策略b')


def stats(data, t):
    meta, times, states, index, events, summary = data
    row = states[max(0, bisect_right(times, t) - 1)]
    alive = Counter(info['type'] for key, info in meta['entities'].items()
                    if row[index[int(key)], 3] > 0 and row[index[int(key)], 4])
    destroyed = {e['target'] for e in events if e['kind'] == 'objective_destroyed' and e['t'] <= t}
    objectives = summary['objectives']
    score = 100 * sum(o['weight'] for o in objectives if o['id'] in destroyed) / sum(o['weight'] for o in objectives)
    counts = [sum(o['type'] == kind and o['id'] in destroyed for o in objectives) for kind in (9400, 9600)]
    return score, counts, sum(alive[k] for k in (21000, 21001, 21002)), len(objectives) - len(destroyed)


class PairTimeline:
    def __init__(self, pair):
        self.duration, self.intro, self.outro = 41, 0, 1
        end = max(float(data[1][-1]) for data in pair)
        events = [e for data in pair for e in data[4]]
        scoring = [e['t'] for e in events if e['kind'] == 'objective_destroyed']
        hits = [dict(hit, kind='hit') for data in pair for hit in data[0]['damage']]
        last = max(scoring) if scoring else max((h['t'] for h in hits), default=0)
        cut = min(end, last + 3)
        self.fast_start = cut
        self.sim = np.linspace(0, cut, max(2, int(cut * 5) + 1))
        density = np.full_like(self.sim, 1 / 35)
        for event in events + hits:
            if event['t'] <= cut:
                scale = 1 / 3 if event['kind'] == 'objective_destroyed' else 1 / 10
                density = np.maximum(density, scale * np.maximum(0, 1 - np.abs(self.sim - event['t']) / 5))
        integral = np.r_[0, np.cumsum((density[1:] + density[:-1]) * np.diff(self.sim) / 2)]
        tail = 1.5 if cut < end else 0
        self.video = integral / integral[-1] * (40 - tail)
        if tail:
            self.sim = np.r_[self.sim, end]
            self.video = np.r_[self.video, 40]

    def simulation_time(self, t):
        return float(np.interp(t, self.video, self.sim))

    def video_time(self, t):
        return float(np.interp(t, self.sim, self.video))


class MapPainter(ReplayPainter):
    RED_TRAIL_WIDTHS = {21000: 12, 21001: 9, 21002: 6}

    def banner(self, *args, **kwargs):
        pass

    def draw_fast_forward(self, *args):
        pass

    def event_feed(self, *args, **kwargs):
        pass

    def draw_troops(self, *args):
        pass

    def draw_timeline(self, *args, **kwargs):
        pass


class Comparison:
    def __init__(self, rounds, labels, font, latin_font, fps, caption):
        self.rounds, self.labels, self.fps, self.caption = rounds, labels, fps, caption
        self.font_file, self.latin_font = str(font), str(latin_font)
        self.fonts = {}

    def text(self, s, value, pos, size=22, color=(229, 236, 244)):
        if size not in self.fonts:
            self.fonts[size] = pg.font.Font(self.font_file, size)
        image = self.fonts[size].render(value, True, color)
        if pos[0] + image.get_width() > s.get_width() or pos[1] + image.get_height() > s.get_height():
            raise ValueError(f'文字超出画面: {value}')
        s.blit(image, pos)

    def header(self, data, t, n):
        s = pg.Surface((924, 168))
        s.fill((20, 34, 49))
        score, destroyed, alive, remaining = stats(data, t)
        objectives = data[5]['objectives']
        counts = Counter(o['type'] for o in objectives)
        self.text(s, RED_NAMES[n], (20, 22), 30, COLORS[n])
        self.text(s, '完整摧毁得分', (256, 18), 19)
        self.text(s, f'{score:.2f}', (249, 52), 49, COLORS[n])
        values = (f'母巢 {destroyed[0]}/{counts[9400]}', f'哨卫巢 {destroyed[1]}/{counts[9600]}',
                  f'红方在场 {alive}', f'蓝方虫巢 {remaining}')
        for i, label in enumerate(values):
            x, y = 415 + i % 2 * 125, 25 + i // 2 * 59
            pg.draw.rect(s, (31, 48, 65), (x, y, 119, 47), border_radius=8)
            self.text(s, label, (x + 7, y + 10), 18)
        events = sorted((e for e in data[4] if e['t'] <= t and e['kind'] in
                        ('objective_destroyed', 'dark_discovered', 'satellite')), key=lambda e: e['t'], reverse=True)[:4]
        weights = {o['id']: o['weight'] for o in objectives}
        for i, event in enumerate(events):
            y = 12 + i * 38
            scored = event['kind'] == 'objective_destroyed'
            pg.draw.rect(s, (67, 47, 28) if scored else (31, 48, 65), (676, y, 230, 34), border_radius=7)
            stamp = f'{int(event["t"])//60:02}:{int(event["t"])%60:02}'
            if scored:
                gain = 100 * weights[event['target']] / sum(weights.values())
                label = f'{NAMES[event["type"]]}摧毁 +{gain:.2f}'
            else:
                label = '发现暗巢' if event['kind'] == 'dark_discovered' else '天眼启用'
            self.text(s, f'{stamp} {label}', (683, y + 6), 16,
                      (249, 202, 139) if scored else (199, 217, 235))
        return s

    def painter(self, data, timeline):
        data = list(data)
        meta = dict(data[0])
        area = dict(meta['map_area'])
        center = (area['yMin'] + area['yMax']) / 2
        height = (area['xMax'] - area['xMin']) * 804 / 924
        meta['map_area'] = dict(area, yMin=center - height / 2, yMax=center + height / 2)
        data[0] = meta
        return MapPainter(*data, timeline, font_file=self.font_file, latin_font_file=self.latin_font), area

    def summary(self, background):
        panel = pg.transform.smoothscale(pg.transform.smoothscale(background, (96, 54)), (1920, 1080))
        dark = pg.Surface((1920, 1080), pg.SRCALPHA)
        dark.fill((4, 10, 20, 140))
        panel.blit(dark, (0, 0))
        box = pg.Rect(280, 290, 1360, 500)
        pg.draw.rect(panel, (22, 36, 52), box, border_radius=26)
        pg.draw.rect(panel, (85, 112, 135), box, 1, border_radius=26)
        self.text(panel, '两回合完整结果', (350, 324), 43)
        self.text(panel, self.caption, (350, 384), 25)
        for i, pair in enumerate(self.rounds):
            y = 456 + i * 152
            self.text(panel, self.labels[i], (350, y), 28)
            for n, data in enumerate(pair):
                score, destroyed, _, _ = stats(data, math.inf)
                yy = y + n * 65
                self.text(panel, RED_NAMES[n], (445, yy), 25, COLORS[n])
                pg.draw.rect(panel, (39, 57, 75), (635, yy + 10, 510, 24), border_radius=8)
                pg.draw.rect(panel, COLORS[n], (635, yy + 10, round(510 * score / 100), 24), border_radius=8)
                self.text(panel, f'{score:.2f}', (1170, yy), 31, COLORS[n])
                total = sum(o['type'] == 9400 for o in data[5]['objectives'])
                self.text(panel, f'母巢 {destroyed[0]}/{total}', (1390, yy + 3), 24)
        return panel

    def frames(self):
        icons = Icons()
        for r, pair in enumerate(self.rounds):
            timeline = PairTimeline(pair)
            painters = [self.painter(data, timeline) for data in pair]
            for frame in range(41 * self.fps):
                vt = frame / self.fps
                t = timeline.simulation_time(vt)
                speed = (timeline.simulation_time(vt + 1 / self.fps) - t) * self.fps
                s = pg.Surface((1920, 1080))
                s.fill((9, 17, 29))
                self.text(s, f'ROUND {r+1} / 2 · 蓝方 {self.labels[r]}', (24, 13), 26)
                entries = ((21000, 'draw_destroyer'), (21001, 'draw_assault'), (21002, 'draw_scavenger'),
                           (9400, 'draw_hive'), (9600, 'draw_sentry_hive'), (9500, 'draw_dark_hive'), (24000, 'draw_swarm'))
                for i, (kind, function) in enumerate(entries):
                    x = 435 + i * 145
                    getattr(icons, function)(s, x, 32, 22)
                    self.text(s, NAMES[kind], (x + 21, 17), 20)
                self.text(s, f'{int(t)//60:02}:{int(t)%60:02}', (1550, 5), 37)
                self.text(s, f'{speed:.1f}x', (1740, 15), 25, (180, 200, 219))
                scores = [stats(data, t)[0] for data in pair]
                for n, (data, (painter, area)) in enumerate(zip(pair, painters)):
                    x = 24 + n * 948
                    image = painter.render(vt, simulation_seconds=min(t, data[1][-1]))
                    tl, br = painter.point(area['xMin'], area['yMax']), painter.point(area['xMax'], area['yMin'])
                    boundary = pg.Rect(min(tl[0], br[0]), min(tl[1], br[1]), abs(br[0]-tl[0]), abs(br[1]-tl[1]))
                    pg.draw.rect(image, (85, 113, 135), boundary, 1)
                    s.blit(pg.transform.smoothscale(image.subsurface(painter.map_rect), (924, 804)), (x, 252))
                    s.blit(self.header(data, t, n), (x, 76))
                    if scores[n] > scores[1-n]:
                        pg.draw.rect(s, COLORS[n], (x, 76, 924, 980), 2, border_radius=4)
                    if timeline.fast_start <= t < timeline.sim[-1]:
                        badge = pg.Surface((182, 36), pg.SRCALPHA)
                        badge.fill((24, 38, 52, 215))
                        self.text(badge, '>> 尾段快进', (12, 3), 21, (184, 201, 218))
                        s.blit(badge, (x + 725, 267))
                yield s
            print(f'回合 {r+1} 渲染完成', flush=True)
        summary = self.summary(s)
        for _ in range(8 * self.fps):
            yield summary


def main():
    parser = argparse.ArgumentParser(description='两种红方、两种蓝方日志生成90秒双屏对比视频')
    parser.add_argument('--round', dest='rounds', nargs=3, action='append', required=True,
                        metavar=('BLUE', 'RED_A_LOG', 'RED_B_LOG'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--font-file', type=Path, required=True, help='中文字体文件')
    parser.add_argument('--latin-font-file', type=Path, help='地图数字字体；省略时使用中文字体')
    parser.add_argument('--caption', default='', help='已核实的地图、种子等说明')
    parser.add_argument('--fps', type=int, default=20)
    args = parser.parse_args()
    if len(args.rounds) != 2 or not 1 <= args.fps <= 60:
        parser.error('必须提供两组 --round，fps 范围为1至60')
    if args.output.exists() or args.output.suffix.lower() != '.mp4':
        parser.error('输出须为尚不存在的 .mp4 文件')
    latin = args.latin_font_file or args.font_file
    if not args.font_file.is_file() or not latin.is_file():
        parser.error('字体文件不存在')
    rounds = [tuple(load(Path(path)) for path in row[1:]) for row in args.rounds]
    for pair in rounds:
        if pair[0][0]['map_area'] != pair[1][0]['map_area']:
            raise ValueError('同回合两局地图范围不同')
        for data in pair:
            if data[1][-1] <= 0 or not math.isclose(stats(data, math.inf)[0], data[5]['score'], abs_tol=1e-8):
                raise ValueError('日志时间范围或完整摧毁计分不一致')
    pg.font.init()
    comparison = Comparison(rounds, [row[0] for row in args.rounds], args.font_file, latin, args.fps, args.caption)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(FFMPEG), '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', '1920x1080', '-r', str(args.fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-preset', 'veryfast', '-crf', '19', '-threads', '2', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(args.output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=PROCESS_FLAGS) as process:
        try:
            for surface in comparison.frames():
                process.stdin.write(pg.image.tobytes(surface, 'RGB'))
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('视频编码失败')
    subprocess.run([str(FFMPEG), '-v', 'error', '-xerror', '-i', str(args.output), '-f', 'null', '-'],
                   check=True, creationflags=PROCESS_FLAGS)
    receipt = {'video': str(args.output.resolve()), 'duration_seconds': 90,
               'resolution': [1920, 1080], 'full_decode': True,
               'rounds': [{'blue': row[0], 'logs': row[1:],
                          'scores': [stats(data, math.inf)[0] for data in pair],
                          'satellite_uses': [sum(e['kind'] == 'satellite' for e in data[4]) for data in pair]}
                         for row, pair in zip(args.rounds, rounds)]}
    args.output.with_suffix('.receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
