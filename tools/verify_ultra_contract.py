"""Verify official engine, scenarios and blue policies against the input ZIP."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT.parent / 'competition-platform-env-pku.zip'


def main():
    hashes = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            relative = entry.filename.split('/', 1)[1]
            if relative.startswith(('envengine/', 'scenarios/', 'blue_defense/')) or relative in (
                'simulator.py', 'main.py', 'user_agents/base/base_agent.py',
                'user_agents/base/deployment.py', 'user_agents/red_checker.py'):
                expected = hashlib.sha256(archive.read(entry)).hexdigest()
                actual = hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
                assert actual == expected, relative
                hashes[relative] = actual
    inventories = {}
    for prefix, count in [('E', 6), ('M', 6), ('H', 8)]:
        for index in range(1, count+1):
            name = f'{prefix}{index:02}'
            scene = json.loads((ROOT/'scenarios'/f'{name}.json').read_text())
            p = scene['imagineProfile']
            rows = [r['entity'] for r in p['entityList']]
            inventories[name] = {str(t): sum(e['entityType']==t for e in rows)
                                 for t in (21000,21001,21002,9400,9600,9500,24000)}
            assert inventories[name]['21002'] == {'E':65,'M':98,'H':164}[prefix]
            assert p['simStep']==1000 and p['simEndLogicTime']==3000000
            assert all(e['pos']['z']==(2000 if e['entityType']==21002 else 3000)
                       for e in rows if e['entityType'] in (21000,21001,21002))
    result = dict(status='passed', archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                  official_file_count=len(hashes), official_hashes=hashes, inventories=inventories)
    output = ROOT/'results/migration/official_contract.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(f'PASS: {len(hashes)} official files unchanged, all 20 scene inventories verified')


if __name__ == '__main__':
    main()
