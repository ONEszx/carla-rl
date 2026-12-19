from __future__ import annotations
import argparse,csv,json,re
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('--log',required=True); p.add_argument('--method',required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--output-dir',required=True); a=p.parse_args()
s=Path(a.log).read_text(encoding='utf-8',errors='ignore')
def get(k):
 m=re.findall(rf'^{k}=([-+0-9.eE]+)',s,re.M)
 if not m: raise RuntimeError(f'missing {k}')
 return float(m[-1])
row={'method':a.method,'seed':a.seed,'avg_reward':get('avg_reward'),'avg_cost':get('avg_cost'),'avg_steps':get('avg_steps'),'collision_rate':get('collision_rate'),'offroad_rate':get('offroad_rate')}
out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); (out/'summary.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
print(json.dumps(row))
