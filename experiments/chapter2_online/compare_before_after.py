"""Compare the original offline checkpoint and adapted checkpoint on identical maps."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
EVAL=ROOT/"experiments"/"chapter2_online"/"evaluate_adaptation.py"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--before_ckpt",required=True); p.add_argument("--before_id",type=int,default=100)
    p.add_argument("--after_ckpt",required=True); p.add_argument("--after_id",type=int,default=None)
    p.add_argument("--maps",nargs="+",default=["Town10HD_Opt","Town03"])
    p.add_argument("--num_episodes",type=int,default=5); p.add_argument("--max_steps",type=int,default=300)
    p.add_argument("--number_of_vehicles",type=int,default=0); p.add_argument("--device",default="cuda")
    p.add_argument("--output_dir",required=True)
    a=p.parse_args(); out=Path(a.output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    specs=[("before",a.before_ckpt,a.before_id),("after",a.after_ckpt,a.after_id)]
    for name,ckpt,model_id in specs:
        cmd=[sys.executable,str(EVAL),"--ckpt_dir",ckpt,"--maps",*a.maps,"--num_episodes",str(a.num_episodes),
             "--max_steps",str(a.max_steps),"--number_of_vehicles",str(a.number_of_vehicles),"--device",a.device,
             "--output_dir",str(out/name)]
        if model_id is not None: cmd += ["--model_id",str(model_id)]
        subprocess.run(cmd,cwd=str(ROOT),check=True)
    before={x["map"]:x for x in json.loads((out/"before"/"evaluation.json").read_text())}
    after={x["map"]:x for x in json.loads((out/"after"/"evaluation.json").read_text())}
    comparison=[]
    for town in a.maps:
        row={"map":town,"before":before[town],"after":after[town],
             "reward_delta":after[town]["avg_reward"]-before[town]["avg_reward"],
             "cost_delta":after[town]["avg_cost"]-before[town]["avg_cost"]}
        comparison.append(row)
    (out/"comparison.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")
    print(json.dumps(comparison,indent=2))

if __name__=="__main__": main()
