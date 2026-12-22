import fcntl,os,subprocess,sys
from plan import *
mode=sys.argv[1]
assert mode in ('full','cpu','smoke')
rank=int(sys.argv[2]); count=int(sys.argv[3])
assert 0<=rank<count
root=Path("work")/mode
(root/'results').mkdir(exist_ok=True,parents=True)
lock=(root/f'lock{rank}').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=dict(mode=mode,workers=count,files=fingerprint(),jobs=jobs(mode,count))
p=root/'configuration.json'
if p.exists():assert load(p)==cfg
else:put(p,cfg)
print(mode,rank,'inputs',sum(j['rank']==rank for j in cfg['jobs']),flush=True)
subprocess.run([sys.executable,'-Bu','worker.py',str(root),str(rank)],pass_fds=(lock.fileno(),),check=True)
print('SHARD_COMPLETE',mode,rank)
if count==1:subprocess.run([sys.executable,'-B','report.py',str(root)],check=True)
