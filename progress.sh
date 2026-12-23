#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 - <<'PY'
import json,datetime as dt,pathlib,os,gzip
p=pathlib.Path
def load(path):return json.loads(p(path).read_text())
def stamp(t):return dt.datetime.fromtimestamp(t,dt.timezone(dt.timedelta(hours=8))).strftime('%m-%d %H:%M:%S')
def inventory(folder, suffix):
 if not folder.is_dir(): return set()
 with os.scandir(folder) as files:
  return {f.name[:-len(suffix)] for f in files if f.name.endswith('_keypoints'+suffix)}
root=p('datasets/soma')
if p('state/extracted.done').exists(): print('SMPL 已解压',p('state/extracted.done').read_text().strip())
elif p('datasets/smpl_filtered').is_dir():
 with os.scandir('datasets/smpl_filtered') as entries:
  n=sum(1 for f in entries if f.name.endswith('.pkl'))
  if n:print('SMPL 已解压',n,'/ 131455')
if (root/'quality.done').exists():
 q=load(root/'quality.done')
 print('质检',q['total'],'通过',q['passed'],'复核',q['review'],'错误',q['errors'],'本轮准入',q['accepted'])
elif (root/'retarget.done').exists(): print('重定向已生成',load(root/'retarget.done')['total'],'条，待质检完成')
elif (root/'jobs/selection.json').exists():
 with gzip.open('configs/repro/soma-index.tsv.gz','rt') as f:
  frames={a[0]:int(a[1]) for a in (line.split('\t') for line in f)}
 for name,sub,ext in [('关键点','keypoints','.json'),('求解','solved','.npz'),('机器人参考','motionlib','.json')]:
  keys=inventory(root/sub,ext)
  print(name,len(keys),'/',len(frames),'按原始帧数 %.2f%%'%(sum(frames.get(k,0) for k in keys)*100/sum(frames.values())))
if p('reports/pairs.json').exists():print('配对统计',load('reports/pairs.json'))
else:print('尚未生成配对清单')
if p('state/pipeline.json').exists():
 s=load('state/pipeline.json')
 print('阶段',s['stage'],s['phase'],s.get('reason',''))
for f in sorted(p('experiments').glob('*/progress.json'),key=lambda x:x.stat().st_mtime):
 d=load(f)
 print(d['stage'],d['status'],'%.2f%%'%d['percent'],'更新',d['step'],'本阶段预计结束',stamp(d['deadline']),'最近更新',stamp(d['updated']))
for f in [p('reports/t1_v11_zero/metrics_eval.json')]:
 if not f.exists():continue
 d=load(f);print(f.parent.name,'96 段通过',96-len(d['failed_keys']),'平均完成度 %.2f%%'%(100*d['eval/success/progress_rate']))
if p('checkpoints/best/score.json').exists():print('已验证最佳',load('checkpoints/best/score.json'))
PY
