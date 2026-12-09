"""DeepSeek reads the frozen Markdown; code never substitutes a plan choice."""
import json,re,uuid
from pathlib import Path
from features import project
from prepare import HERE,PLANS,read,save,digest,verify_policy
from api_client import Client,load_key,canonical

AUTHOR_SYSTEM='''你是DeepSeek经验作者。输入是一棵从合法匿名功能分箱及五种子历史均分学习的小型收益分区树。
任务是审核并将它转换成可执行的MD经验所需结构。树是程序训练的，不能声称你独立发现其分裂。
它仅用于已知20张开发图的拟合，存在13个叶子且多个仅1张图，留一地图检验明显退化。
必须把这种过拟合事实放在summary与limitations，不能称为陌生匿名地图保证。
不能使用地图名、种子、实体ID、精确全向量指纹、暗巢位置或未来结果。每条规则只保留输入的功能区间条件。
不要改变叶子条件、合并分箱或发明新动作。每叶从该叶历史均分最高的tied_best中选择一个方案。
这里审核的是已知开发集拟合经验：不因样本少而把最优叶子偷偷改成A09；将不可靠性单独写入scope和reason。
所有叶子必须覆盖，解释功能条件、样本量及为何只是局部经验，不编造因果机制。
输出JSON：{"summary":"含任务范围及过拟合警示", "rules":[{"leaf":"L01","all_conditions":[与输入完全一致],"choice":"A00","reason":"说明","scope":"已知开发分布/单样本假设"}],"limitations":["局限"]}。
母巢距离极差不是中位距离，静态预算不是实际毁伤，暗巢HP=2是公开规则但位置/总数未知。'''

SELECT_SYSTEM='''你是DeepSeek开局选择器，当前明确运行“已知开发集拟合经验”配置。
请阅读冻结的MD经验，根据当前匿名合法功能分箱找出唯一满足全部条件的叶子，选择该叶推荐的A00到A11。
这是检验你是否稳定执行已学习经验，不是重新设计策略。不得改阈值、忽略条件或自行退回A09。
仅输出JSON：{"choice":"A00","leaf":"L01","reason":"指出匹配条件与局限"}。
不要读地图身份或未来成绩。单样本/过拟合局限需要保留，但不改变本开发集拟合模式的叶子推荐。
若文档条件不能唯一匹配，明确返回{"error":"..."}，不得编造选择。'''

def validate_author(value,partition):
    rules=value.get('rules',[]);expected={x['leaf']:x for x in partition['leaves']}
    if len(rules)!=len(expected) or {x['leaf'] for x in rules}!=set(expected):raise ValueError('Missing or duplicate leaves')
    for x in rules:
        src=expected[x['leaf']]
        if x['all_conditions']!=src['all_conditions'] or x['choice'] not in src['tied_best']:raise ValueError('Author changed learned conditions or optimum')
        if not isinstance(x.get('reason'),str) or not isinstance(x.get('scope'),str):raise ValueError('Missing scope')
    if not isinstance(value.get('summary'),str) or not isinstance(value.get('limitations'),list):raise ValueError('Malformed experience')
    if re.search(r'\b[EMH]0[1-8]\b',canonical(value)):raise ValueError('Map labels in experience')
    return value

def render(value,partition):
    lines=['# DeepSeek A00–A11 经验：已知20图拟合版','',
      '**适用范围：已知20张开发地图的五种子均分最优选择。不得声称对陌生地图或未来随机单局每次最优。**','',
      '来源：程序在合法功能分箱上学习收益分区；DeepSeek 实际审核并编写下述经验。不是 DeepSeek 权重微调。','',value['summary'],'',
      '## 执行方式','',
      '每条规则的所有条件必须同时满足。类别名称必须精确按给定分箱解释；不在集合内就是不匹配。只有唯一匹配的叶子可用于选择。未列出的特征无需相等；不得匹配地图身份或完整特征指纹。','']
    src={x['leaf']:x for x in partition['leaves']}
    for x in sorted(value['rules'],key=lambda x:x['leaf']):
        lines += [f"## {x['leaf']}：选择 {x['choice']}",'','同时满足：','']
        for c in x['all_conditions']:lines.append(f"- `{c['feature']}` 属于 {{{', '.join(c['allowed_bins'])}}}。")
        lines += ['',f"支持样本：{src[x['leaf']]['support_maps']} 张开发地图。",'',x['reason'],'',f"边界：{x['scope']}",'']
    lines += ['## 重要局限','',*['- '+str(t) for t in value['limitations']],'',
      '- 深度6收益树在已知20图拟合20/20，但留一地图重训仅5/20，均分86.9882：这是明确的过拟合证据，不是泛化成功。',
      '- 静态预算和ETA为合法公开信息的规划估计，不是未来真实伤害。基础策略、仿真规则和12套方案均未改动。',
      '- 以前的88.8922分经验版本独立保留；本拟合版不自动替代它作为陌生地图的默认策略。','']
    return '\n'.join(lines)

def validate_choice(value):
    if value.get('choice') not in PLANS or not isinstance(value.get('leaf'),str) or not isinstance(value.get('reason'),str):raise ValueError('Missing actual DeepSeek choice; no default')
    return value

def request(features,markdown):
    return {'mode':'known_development_fit','experience_markdown':markdown,'current_anonymous_legal_features':features}

def choose(observation,*,client=None,audit_dir=None):
    verify_policy();checkpoint=read(HERE/'selector_checkpoint.json')
    if checkpoint['experience_md_sha256']!=digest(HERE/'experience.md'):raise RuntimeError('Frozen MD changed')
    for name,sha in checkpoint['source_sha256'].items():
        if digest(HERE/name)!=sha:raise RuntimeError('Frozen selector changed')
    client=client or Client(load_key())
    if client.model!=checkpoint['model']:raise RuntimeError('Unexpected model')
    payload=request(project(observation),(HERE/'experience.md').read_text())
    return validate_choice(client.call(SELECT_SYSTEM,payload,audit_dir or HERE/'deployment_calls'/uuid.uuid4().hex,32768))
