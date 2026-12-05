"""Create five separate Chapter-2 adaptation-dynamics figures."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from publication_svg import Axes,PALETTE,circle,legend,line,nice_ticks,polygon,polyline,save_svg
COLORS={"fixed":PALETTE["gold"],"v4":PALETTE["teal"]}
T={"en":{"fixed":"Fixed mixing","v4":"V4 decoupled adaptation","reward":"Collection reward","cost":"Collection safety cost","bc":"BC Loss","ql":"Q-guidance","critic":"Critic TD Loss","x":"Target-domain interactions"},"zh":{"fixed":"固定离线/在线混合","v4":"V4解耦适应","reward":"在线采集奖励（Reward）","cost":"在线采集安全代价（Cost）","bc":"BC Loss","ql":"Q-guidance","critic":"Critic TD Loss","x":"累计交互步数"}}
def summarize(paths):
 runs=[]
 for p in paths:
  d=np.load(p);runs.append({k:np.asarray(d[k],dtype=float) for k in d.files})
 n=min(len(r["epoch"]) for r in runs);out={}
 for k in ["epoch","reward","cost","bc_loss","ql_loss","critic_loss"]:
  arr=np.asarray([r[k][:n] for r in runs]);out[k]=(arr.mean(0),arr.std(0,ddof=1))
 return out
def draw(curves,metric,ylabel,xlabel,t,out):
 allv=[]
 for c in curves.values():m,s=c[metric];allv+=(m-s).tolist()+(m+s).tolist()
 lo,hi=min(allv),max(allv);pad=(hi-lo)*.09 or 1;lo=0 if min(allv)>=0 else lo-pad;hi+=pad;xs=(next(iter(curves.values()))["epoch"][0]*200).tolist();W,H=1080,820;body=[];body+=legend([(t[k],COLORS[k]) for k in ["fixed","v4"]],300,45,340);ax=Axes(145,90,865,560,min(xs),max(xs),lo,hi);body+=ax.frame(xs,nice_ticks(lo,hi,5),xlabel,ylabel,xfmt=lambda v:f"{int(v)}")
 for xv in [600,800]:body.append(line(ax.sx(xv),ax.y,ax.sx(xv),ax.y+ax.h,PALETTE["muted"],1.1,"5 5",.75))
 for name,c in curves.items():
  m,s=c[metric];upper=[(ax.sx(x),ax.sy(min(hi,a+b))) for x,a,b in zip(xs,m,s)];lower=[(ax.sx(x),ax.sy(max(lo,a-b))) for x,a,b in zip(xs,m,s)][::-1];body.append(polygon(upper+lower,COLORS[name],.16));pts=[(ax.sx(x),ax.sy(a)) for x,a in zip(xs,m)];body.append(polyline(pts,COLORS[name],3));body.extend(circle(x,y,5,COLORS[name]) for x,y in pts)
 save_svg(out,W,H,body)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--fixed",nargs="+",required=True);ap.add_argument("--v4",nargs="+",required=True);ap.add_argument("--selection_json");ap.add_argument("--language",choices=["en","zh"],default="zh");ap.add_argument("--output_dir",required=True);a=ap.parse_args();t=T[a.language];curves={"fixed":summarize(a.fixed),"v4":summarize(a.v4)};o=Path(a.output_dir);o.mkdir(parents=True,exist_ok=True)
 for metric,label,stem in [("reward",t["reward"],"collection_reward"),("cost",t["cost"],"collection_cost"),("bc_loss",t["bc"],"bc_loss"),("ql_loss",t["ql"],"q_guidance"),("critic_loss",t["critic"],"critic_td_loss")]:draw(curves,metric,label,t["x"],t,o/f"ch2_{stem}_{a.language}.svg")
 print(o.resolve())
if __name__=="__main__":main()
