"""Create separate Chapter-2 V4 effect-size plots for source and other domains."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from publication_svg import PALETTE,circle,line,save_svg,text
T={"en":{"reward":"Reward","cost":"Safety cost","stability":"Across-seed reward variability","collision":"Collision rate","offroad":"Off-road rate"},"zh":{"reward":"奖励","cost":"安全代价","stability":"训练种子间奖励波动","collision":"碰撞率","offroad":"越界率"}}
def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def gain(n,o):return (n/o-1)*100
def red(n,o):return (1-n/o)*100
def rate(n,o):return 100.0 if o>0 and n==0 else (red(n,o) if o>0 else 0.0)
def rows(d,t,source):
 f,v=d["fixed"],d["v4"];r=[(t["reward"],gain(v["reward"],f["reward"])),(t["cost"],red(v["cost"],f["cost"])),(t["stability"],red(v["reward_std_train_seed"],f["reward_std_train_seed"]))]
 if source:r.append((t["collision"],rate(v["collision_rate"],f["collision_rate"])))
 r.append((t["offroad"],rate(v["offroad_rate"],f["offroad_rate"])));return r
def draw(data,out):
 W,H=1080,780;body=[];lo,hi=-30,110;x0=380;pw=615;sx=lambda v:x0+(v-lo)/(hi-lo)*pw
 for v in [-25,0,25,50,75,100]:
  xx=sx(v);body.append(line(xx,65,xx,660,PALETTE["ink"] if v==0 else PALETTE["grid"],1.5 if v==0 else 1));body.append(text(xx,700,f"{v:+d}%",16,fill=PALETTE["muted"]))
 gap=550/len(data)
 for i,(name,val) in enumerate(data):
  yy=110+(i+.5)*gap;color=PALETTE["teal"] if val>=0 else PALETTE["red"];end=sx(max(lo,min(hi,val)));body.append(text(105,yy+6,name,19,"start"));body.append(line(sx(0),yy,end,yy,color,3.5));body.append(circle(end,yy,6,color));body.append(text(end+(12 if val>=0 else -12),yy+5,f"{val:+.1f}%",16,"start" if val>=0 else "end",weight="bold",fill=color))
 save_svg(out,W,H,body)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--town03",required=True);ap.add_argument("--town10",required=True);ap.add_argument("--language",choices=["en","zh"],default="zh");ap.add_argument("--output_dir",required=True);a=ap.parse_args();t=T[a.language];other,src=load(a.town03),load(a.town10);o=Path(a.output_dir);o.mkdir(parents=True,exist_ok=True);draw(rows(src,t,True),o/f"ch2_v4_effect_source_domain_{a.language}.svg");draw(rows(other,t,False),o/f"ch2_v4_effect_other_domain_{a.language}.svg");print(o.resolve())
if __name__=="__main__":main()
