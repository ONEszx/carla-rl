"""Fair same-world evaluation for multiple checkpoints with a shared seed."""
from __future__ import annotations
import argparse, csv, json, re, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
EVAL=ROOT/'example'/'run_dql_in_carla.py'
METRICS=('avg_reward','avg_cost','avg_steps','collision_rate','offroad_rate')

def parse_spec(text):
    # name=checkpoint_dir:model_id
    name, value=text.split('=',1); directory, model_id=value.rsplit(':',1)
    return name,directory,int(model_id)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--method',action='append',required=True,help='name=checkpoint_dir:model_id')
    p.add_argument('--num_episodes',type=int,default=5); p.add_argument('--max_steps',type=int,default=300)
    p.add_argument('--seed',type=int,default=123); p.add_argument('--device',default='cpu')
    p.add_argument('--number_of_vehicles',type=int,default=50); p.add_argument('--town',default='Town03',choices=['Town03']); p.add_argument('--output_dir',required=True)
    a=p.parse_args(); out=Path(a.output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,directory,model_id in map(parse_spec,a.method):
        cmd=[sys.executable,str(EVAL),'--ckpt_dir',str(Path(directory).resolve()),'--model_id',str(model_id),
             '--num_episodes',str(a.num_episodes),'--max_steps',str(a.max_steps),'--seed',str(a.seed),
             '--number_of_vehicles',str(a.number_of_vehicles),'--number_of_walkers','0','--town',a.town,'--device',a.device]
        print(f'\n[Evaluate] {name}',flush=True)
        proc=subprocess.run(cmd,cwd=str(ROOT),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (out/f'{name}.log').write_text(proc.stdout,encoding='utf-8'); print(proc.stdout)
        if proc.returncode: raise SystemExit(proc.returncode)
        row={'method':name}
        for key in METRICS:
            m=re.search(rf'^{key}=([-+0-9.eE]+)$',proc.stdout,re.MULTILINE)
            if not m: raise RuntimeError(f'Missing {key} for {name}')
            row[key]=float(m.group(1))
        rows.append(row)
    (out/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['method',*METRICS]); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows,indent=2))
if __name__=='__main__': main()
