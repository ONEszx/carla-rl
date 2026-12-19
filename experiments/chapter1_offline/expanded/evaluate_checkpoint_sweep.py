"""Evaluate saved project checkpoints on Town03 with 50 background vehicles."""
from __future__ import annotations
import argparse,csv,json,re,subprocess,sys
from pathlib import Path
import carla

ROOT=Path(__file__).resolve().parents[3]
RUNNER=ROOT/'example'/'run_dql_in_carla.py'

def cleanup(port:int):
    try:
        c=carla.Client('localhost',port); c.set_timeout(10); w=c.get_world()
        actors=[a for a in w.get_actors() if a.type_id.startswith(('vehicle.','sensor.','walker.'))]
        for a in actors:
            try: a.destroy()
            except RuntimeError: pass
        print(f'[cleanup] destroyed={len(actors)}',flush=True)
    except Exception as e: print(f'[cleanup] warning: {e}',flush=True)

def parse(text):
    keys=('avg_reward','avg_cost','avg_steps','collision_rate','offroad_rate')
    out={}
    for k in keys:
        ms=re.findall(rf'^{k}=([-+0-9.eE]+)',text,re.M)
        if not ms: raise RuntimeError(f'missing {k}')
        out[k]=float(ms[-1])
    return out

def main():
    default_root = ROOT / 'outputs' / 'chapter1_offline' / 'ablations'
    p=argparse.ArgumentParser()
    p.add_argument('--output-dir',required=True)
    p.add_argument('--episodes',type=int,default=1)
    p.add_argument('--max-steps',type=int,default=300)
    p.add_argument('--vehicles',type=int,default=50)
    p.add_argument('--port',type=int,default=2000)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seeds',default='123,321,777', help='CARLA evaluation seeds')
    p.add_argument('--checkpoint-seed',type=int,default=0, help='Training seed directory to evaluate')
    p.add_argument('--methods',default=(
        f'BC:{default_root / "params_bc"}:bc:1,10,30,50,70,100;'
        f'Diffusion_QL:{default_root / "params_baseline"}:dql:1,10,30,50,70,100;'
        f'Encoder_Only:{default_root / "params_encoder_only"}:dql:10,30,50,70,100;'
        f'Static_Priority:{default_root / "params_static_priority"}:dql:10,30,50,70,100;'
        f'Full_Ours:{default_root / "params_full"}:dql:1,10,30,50,70,100'
    ))
    a=p.parse_args()
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); rows=[]
    for spec in a.methods.split(';'):
        name,ckpt,kind,ids=spec.split(':'); ids=[int(x) for x in ids.split(',')]
        for mid in ids:
            for seed in [int(x) for x in a.seeds.split(',') if x.strip()]:
                run_dir=out/'logs'/name/f'step{mid}'/f'seed{seed}'; run_dir.mkdir(parents=True,exist_ok=True)
                base_ckpt_dir = (ROOT / ckpt).resolve()
                seeded_ckpt_dir = base_ckpt_dir / f'seed_{a.checkpoint_seed}'
                ckpt_dir = seeded_ckpt_dir if seeded_ckpt_dir.is_dir() else base_ckpt_dir
                cmd=[sys.executable,str(RUNNER),'--ckpt_dir',str(ckpt_dir),'--model_id',str(mid),'--method',kind,'--num_episodes',str(a.episodes),'--max_steps',str(a.max_steps),'--seed',str(seed),'--number_of_vehicles',str(a.vehicles),'--number_of_walkers','0','--town','Town03','--reload_world','--device',a.device]
                print('[run]',name,mid,seed,flush=True); env=dict(__import__('os').environ); env['PYTHONUNBUFFERED']='1'; proc=subprocess.run(cmd,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env); (run_dir/'run.log').write_text(proc.stdout,encoding='utf-8',errors='ignore')
                try: metrics=parse(proc.stdout)
                except Exception as e: print('[skip]',e,flush=True); cleanup(a.port); continue
                rows.append({'method':name,'checkpoint_step':mid,'seed':seed,'town':'Town03','number_of_vehicles_background':a.vehicles,**metrics,'process_returncode':proc.returncode}); cleanup(a.port)
    if not rows: raise RuntimeError('no valid evaluation rows')
    fields=list(rows[0]);
    with (out/'checkpoint_sweep.csv').open('w',newline='',encoding='utf-8-sig') as f: w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    (out/'checkpoint_sweep.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print(f'[saved] {len(rows)} rows -> {out}',flush=True)
if __name__=='__main__': main()
