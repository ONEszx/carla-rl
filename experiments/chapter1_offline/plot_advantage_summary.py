"""Create two separate Chapter-1 relative-improvement forest plots."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from publication_svg import PALETTE,circle,legend,line,save_svg,text
T={"en":{"reward":"Reward","cost":"Safety cost","variation":"Reward variability","source":"Source domain","other":"Other domain"},"zh":{"reward":"奖励","cost":"安全代价","variation":"奖励波动","source":"源域","other":"其他域"}}
COL={"source":PALETTE["blue"],"other":PALETTE["red"]}
def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def gain(n,o):return (n/o-1)*100
def red(n,o):return (1-n/o)*100
def metrics(d,b,f):return [gain(d[f]["reward"],d[b]["reward"]),red(d[f]["cost"],d[b]["cost"]),red(d[f]["reward_std_episode"],d[b]["reward_std_episode"])]
def draw(rows,t,out):
 W,H=1080,760;body=[];body+=legend([(t["source"],COL["source"]),(t["other"],COL["other"])],330,45,260);lo,hi=-60,110;x0=370;pw=625;sx=lambda v:x0+(v-lo)/(hi-lo)*pw
 for v in [-50,0,50,100]:
  xx=sx(v);body.append(line(xx,95,xx,640,PALETTE["ink"] if v==0 else PALETTE["grid"],1.5 if v==0 else 1));body.append(text(xx,674,f"{v:+d}%",16,fill=PALETTE["muted"]))
 for i,(name,vs,vo) in enumerate(rows):
  yy=185+i*170;body.append(text(105,yy+5,name,19,"start"))
  for off,val,key in [(-13,vs,"source"),(13,vo,"other")]:
   end=sx(max(lo,min(hi,val)));body.append(line(sx(0),yy+off,end,yy+off,COL[key],3.4));body.append(circle(end,yy+off,6,COL[key]));body.append(text(end+(12 if val>=0 else -12),yy+off+5,f"{val:+.1f}%",16,"start" if val>=0 else "end",weight="bold",fill=COL[key]))
 save_svg(out,W,H,body)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--town10",required=True);ap.add_argument("--town03",required=True);ap.add_argument("--language",choices=["en","zh"],default="zh");ap.add_argument("--output_dir",required=True);a=ap.parse_args();t=T[a.language];src,other=load(a.town10),load(a.town03);names=[t["reward"],t["cost"],t["variation"]];o=Path(a.output_dir);o.mkdir(parents=True,exist_ok=True)
 for stem,b,f in [("overall_improvement","baseline","full"),("priority_replay_gain","encoder_only","full")]:draw(list(zip(names,metrics(src,b,f),metrics(other,b,f))),t,o/f"ch1_{stem}_{a.language}.svg")
 print(o.resolve())
if __name__=="__main__":main()
