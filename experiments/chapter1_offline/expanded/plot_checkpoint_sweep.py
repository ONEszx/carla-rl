"""Plot checkpoint-step evaluation curves without embedded chart titles."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
 p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args(); df=pd.read_csv(a.csv); out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 agg=df.groupby(['method','checkpoint_step'],as_index=False).agg(avg_reward=('avg_reward','mean'),reward_std=('avg_reward','std'),avg_cost=('avg_cost','mean'),cost_std=('avg_cost','std'),avg_steps=('avg_steps','mean'),steps_std=('avg_steps','std'),collision_rate=('collision_rate','mean'),offroad_rate=('offroad_rate','mean'))
 agg.to_csv(out/'checkpoint_sweep_aggregated.csv',index=False,encoding='utf-8-sig')
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 specs=[('avg_reward','reward_vs_checkpoint.png','Average reward'),('avg_cost','cost_vs_checkpoint.png','Safety cost'),('avg_steps','steps_vs_checkpoint.png','Average steps'),('collision_rate','collision_rate_vs_checkpoint.png','Collision rate')]
 for col,file,ylabel in specs:
  fig,ax=plt.subplots(figsize=(7.2,4.4))
  for method,g in agg.groupby('method'):
   g=g.sort_values('checkpoint_step'); ax.plot(g.checkpoint_step,g[col],marker='o',linewidth=1.8,label=method)
  ax.set_xlabel('Training checkpoint');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.25);ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/file,dpi=220);plt.close(fig)
 print(f'[saved] figures -> {out}')
if __name__=='__main__':main()
