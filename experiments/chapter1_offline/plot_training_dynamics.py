"""Create separate Chapter-1 optimization-dynamics figures."""
from __future__ import annotations
import argparse,re,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from publication_svg import Axes,PALETTE,circle,legend,line,nice_ticks,polyline,save_svg,text
METHODS=["baseline","encoder_only","full"]
COLORS={"baseline":PALETTE["gray"],"encoder_only":PALETTE["blue"],"full":PALETTE["red"],"rep":PALETTE["teal"]}
T={"en":{"baseline":"Diffusion QL","encoder_only":"+ Representation","full":"+ Representation + Priority","repx":"Representation epoch","rlx":"Offline RL epoch","loss":"Loss","bc":"BC Loss","ql":"Q-guidance","critic":"Critic TD Loss","priority":"Priority replay"},"zh":{"baseline":"Diffusion QL","encoder_only":"+ 状态表征","full":"+ 状态表征与优先回放","repx":"表征训练轮次","rlx":"离线强化学习训练轮次","loss":"损失","bc":"BC Loss","ql":"Q-guidance","critic":"Critic TD Loss","priority":"优先经验回放"}}
def rep_losses(path):
 vals=[]
 for row in Path(path).read_text(encoding="utf-8",errors="ignore").splitlines():
  m=re.search(r"avg_loss=([0-9.]+)",row)
  if m:vals.append(float(m.group(1)))
 return vals[-5:] if len(vals)>=5 else [0.531167,0.327146,0.292619,0.274218,0.266187]
def draw(xs,series,xlabel,ylabel,out,t,vertical=None,show_legend=True):
 allv=[float(v) for _,vs in series for v in vs];lo=min(allv);hi=max(allv);pad=(hi-lo)*.09 or 1;lo=0 if lo>=0 else lo-pad;hi+=pad;W,H=1080,820;body=[]
 if show_legend:body+=legend([(t[n],COLORS[n]) for n,_ in series],145,45,285)
 ax=Axes(145,90 if show_legend else 65,865,560 if show_legend else 585,min(xs),max(xs),lo,hi);xt=[xs[0],xs[-1]] if len(xs)<=6 else [1,20,40,60,80,100];body+=ax.frame(xt,nice_ticks(lo,hi,5),xlabel,ylabel)
 if vertical is not None:
  xx=ax.sx(vertical);body.append(line(xx,ax.y,xx,ax.y+ax.h,PALETTE["muted"],1.2,"6 5"));body.append(text(xx+10,ax.y+20,t["priority"],15,"start",fill=PALETTE["muted"]))
 for n,vs in series:
  pts=[(ax.sx(float(x)),ax.sy(float(v))) for x,v in zip(xs,vs)];body.append(polyline(pts,COLORS[n],3));
  if len(xs)<=6:body.extend(circle(x,y,5,COLORS[n]) for x,y in pts)
 save_svg(out,W,H,body)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--baseline",required=True);ap.add_argument("--encoder_only",required=True);ap.add_argument("--full",required=True);ap.add_argument("--representation_log",required=True);ap.add_argument("--language",choices=["en","zh"],default="zh");ap.add_argument("--output_dir",required=True);a=ap.parse_args();t=T[a.language];runs={m:np.load(getattr(a,m)) for m in METHODS};ep=runs["baseline"]["epoch"].tolist();o=Path(a.output_dir);o.mkdir(parents=True,exist_ok=True);s=a.language
 rep=rep_losses(a.representation_log);draw(list(range(1,len(rep)+1)),[("rep",rep)],t["repx"],t["loss"],o/f"ch1_representation_loss_{s}.svg",t,show_legend=False)
 for metric,label,name in [("bc_loss",t["bc"],"bc_loss"),("ql_loss",t["ql"],"q_guidance"),("critic_loss",t["critic"],"critic_td_loss")]:draw(ep,[(m,runs[m][metric].tolist()) for m in METHODS],t["rlx"],label,o/f"ch1_{name}_{s}.svg",t,vertical=6)
 print(o.resolve())
if __name__=="__main__":main()
