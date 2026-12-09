"""Use the current V2F experience with legal anonymous deployment features."""
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIT = HERE.parent / 'pku_deepseek_initial_selector_20261122_fitted_experience_r1'
sys.path.insert(0, str(FIT))
from api_client import Client, load_key
from base_features import bucket, point, project as base_projection
from features import FEATURES as FITTED_FEATURES

FEATURES = {key: value for key, value in FITTED_FEATURES.items() if not key.startswith('A')}

PLANS = tuple(f'A{i:02d}' for i in range(24))
SELECT_SYSTEM = '''你是 V2F 的 DeepSeek 开局选择器。当前输入是合法的匿名开局功能分箱。
阅读冻结 Markdown，找到所有条件同时成立的唯一规则，输出其中预先推荐的方案。条件按显示的分箱精确匹配。
可选范围 A00 到 A23。仅返回 JSON {"choice":"A00","leaf":"L01","reason":"简要说明匹配到的功能条件"}。
若没有唯一匹配，返回 {"error":"说明原因"}。未知或不确定条件请明确指出。不要推断地图身份、隐藏目标或后续随机结局。'''
ANONYMITY = re.compile(r'(?<![A-Za-z0-9])(?:[EMH]0[1-8]|seed\s*[1-5])(?![A-Za-z0-9])', re.I)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_text(path, content):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(content, encoding='utf-8')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project(observation):
    """Run the previous geometric projection without compiling unused plans."""
    values = base_projection(observation)
    targets = observation['public_targets'].values()
    mothers = [point(t['pos']) for t in targets if int(t['type']) == 9400]
    sentries = [point(t['pos']) for t in targets if int(t['type']) == 9600]
    span = max(float(p[1]) for p in observation['coordinates']) - min(
        float(p[1]) for p in observation['coordinates'])
    geometry = {
        'mother_nearest_sentry_median_km': median(min(math.dist(p, q) for q in sentries) / 1000 for p in mothers),
        'mother_sentry_neighbors_20km_median': median(sum(math.dist(p, q) <= 20000 for q in sentries) for p in mothers),
        'mother_nearest_neighbor_median_km': median(
            min(math.dist(p, q) for j, q in enumerate(mothers) if i != j) / 1000
            for i, p in enumerate(mothers)) if len(mothers) > 1 else 0,
        'mother_pairwise_distance_median_km': median(
            math.dist(p, q) / 1000 for i, p in enumerate(mothers) for q in mothers[i + 1:]
        ) if len(mothers) > 1 else 0,
        'public_mother_weight_fraction': 5 * len(mothers) / (5 * len(mothers) + 2 * len(sentries)),
        'L_per_10km_deployment_span': sum(
            int(e['type']) == 21002 for e in observation['entities'].values()) / max(1, span / 10000),
        'sentries_without_mother_within_50km': mean(
            float(not any(math.dist(p, q) <= 50000 for q in mothers)) for p in sentries),
    }
    values.update({key: bucket(value, *FEATURES[key]) for key, value in geometry.items()})
    return values


def request(features, markdown, keys):
    return {'experience_markdown': markdown,
            'current_anonymous_legal_features': {key: features[key] for key in keys}}


def ask(client, features, markdown, keys, audit_dir):
    value = client.call(SELECT_SYSTEM, request(features, markdown, keys), audit_dir, 2048)
    if (value.get('choice') not in PLANS or not re.fullmatch(r'L\d{2}', value.get('leaf', ''))
            or not isinstance(value.get('reason'), str)):
        raise ValueError('DeepSeek did not return a usable opening choice')
    return value


def choose(observation, *, client=None, audit_dir=None):
    active = read(HERE / 'active_experience.json')
    markdown_path = HERE / active['path']
    if digest(markdown_path) != active['sha256']:
        raise RuntimeError('V2F experience checksum mismatch')
    client = client or Client(load_key(), model=active['model'])
    if client.model != active['model']:
        raise ValueError('Model differs from the frozen V2F experience')
    features = project(observation)
    audit_dir = audit_dir or HERE / 'deployment_calls' / uuid.uuid4().hex
    return ask(client, features, markdown_path.read_text(encoding='utf-8'),
               active['feature_keys'], audit_dir)
