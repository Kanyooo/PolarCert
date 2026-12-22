"""Verify the reported decisions against saved certificates. No NumPy required."""
import csv,subprocess,sys
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f))
def number(s):
    return F(float(s))
if not __debug__:raise ValueError('Assertions required')
for test in ['lower/original.py','lower/check_3_8.py']:
    subprocess.run([sys.executable,'-B',str(ROOT/test)],check=True)
t=F(1,100)
data=read('comparison.csv')
assert len(data)==17
for r in data:
    v=max(number(r[n]) for n in ('PS2-55','PS2-64','PS3-55','PS3-64'))
    assert number(r['worst_upper'])==v
    assert (v<=t)==(r['certificate']=='pass')
    assert r['mask'].count('1')==int(r['n_fp32'])
    if r['class']=='original':assert v<=t and r['mask']=='111111111101'
    if r['class']=='band' and r['max_m']!='3072':assert v<=t
# Six forced stores. One of four further positions must also be FP32.
survivors=set()
for k in range(4096):
    s=f'{k:012b}'
    if all(s[i]=='1' for i in (0,1,2,3,4,6)) and any(s[i]=='1' for i in (5,7,8,9)) and s.count('1')<=7:survivors.add(s)
assert len(survivors)==4
for mode,n in [('separate',8),('joint',7)]:
    rows=[r for r in data if r['class']=='band' and r['max_m']=='3072' and r['method']==mode]
    assert {r['mask'] for r in rows}==survivors|{'111111110000'}
    assert min(int(r['n_fp32']) for r in rows if number(r['worst_upper'])<=t)==n
rows=read('crosscheck.csv')
assert len(rows)==8
for mode in ('separate','joint'):
    top=max(number(r['bound']) for r in rows if r['method']==mode)
    assert (top<=t)==(mode=='joint')
print('Verified witness sets, decision counts and saved comparisons.')
