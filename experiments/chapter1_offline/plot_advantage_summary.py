"""Create the Town03-only Chapter-1 relative-improvement figure."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_svg import PALETTE, circle, line, save_svg, text
LABELS={"en":{"reward":"Reward","cost":"Safety cost","variation":"Reward variability"},"zh":{"reward":"奖励","cost":"安全代价","variation":"奖励波动"}}
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def gain(n,o): return (n/o-1)*100 if o else 0.0
def reduction(n,o): return (1-n/o)*100 if o else 0.0
def metrics(d,b,f): return [gain(d[f]["reward"],d[b]["reward"]),reduction(d[f]["cost"],d[b]["cost"]),reduction(d[f].get("reward_std_episode",d[f].get("reward_std_evaluation_seed",0.0)),d[b].get("reward_std_episode",d[b].get("reward_std_evaluation_seed",0.0)))]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--town03",required=True); p.add_argument("--language",choices=["en","zh"],default="zh"); p.add_argument("--output_dir",required=True); a=p.parse_args(); d=load(a.town03); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); rows=[]
    for stem,b,f in (("overall_improvement","baseline","full"),("priority_replay_gain","encoder_only","full")):
        rows=[(LABELS[a.language]["reward"],metrics(d,b,f)[0]),(LABELS[a.language]["cost"],metrics(d,b,f)[1]),(LABELS[a.language]["variation"],metrics(d,b,f)[2])]; W,H=1080,650; body=[]; lo,hi=-60,110; x0=370; pw=625; sx=lambda v:x0+(v-lo)/(hi-lo)*pw
        for val in (-50,0,50,100):
            xx=sx(val); body.append(line(xx,65,xx,540,PALETTE["ink"] if val==0 else PALETTE["grid"],1.5 if val==0 else 1)); body.append(text(xx,580,f"{val:+d}%",16,fill=PALETTE["muted"]))
        gap=360/len(rows)
        for i,(name,val) in enumerate(rows):
            yy=110+(i+.5)*gap; color=PALETTE["teal"] if val>=0 else PALETTE["red"]; end=sx(max(lo,min(hi,val))); body.append(text(105,yy+6,name,19,"start")); body.append(line(sx(0),yy,end,yy,color,3.5)); body.append(circle(end,yy,6,color)); body.append(text(end+(12 if val>=0 else -12),yy+5,f"{val:+.1f}%",16,"start" if val>=0 else "end",weight="bold",fill=color))
        save_svg(out/f"ch1_town03_{stem}_{a.language}.svg",W,H,body)
    print(out.resolve())
if __name__=="__main__": main()
