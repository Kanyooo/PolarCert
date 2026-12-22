"""Merge three independently generated shards. Each argument is a work/full directory."""
from plan import *
import sys, shutil
sources=list(map(Path,sys.argv[1:]))
assert sources and __debug__
dest=Path('work/full')
cfg=dict(mode='full',workers=len(sources),files=fingerprint(),jobs=jobs('full',len(sources)))
(dest/'results').mkdir(parents=True,exist_ok=True)
put(dest/'configuration.json',cfg)
seen=set()
for i,d in enumerate(sources):
    assert load(d/'configuration.json')==cfg
    env=load(d/f'device{i}.json')
    assert env['rank']==i and '4090' in env['gpu']
    env.pop('uuid',None)
    put(dest/f'device{i}.json',env)
    expected={t['id'] for t in cfg['jobs'] if t['rank']==i}
    assert {p.stem for p in (d/'results').glob('*.json')}==expected
    for tid in sorted(expected):
        src=d/'results'/(tid+'.json')
        o=load(src);assert o['case']['rank']==i
        sha=o['input']['sha256']
        assert sha not in seen
        seen.add(sha)
        shutil.copyfile(src,dest/'results'/src.name)
print(len(seen),'distinct matrices validated')
