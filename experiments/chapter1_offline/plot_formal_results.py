"""Create Town03-only Chapter-1 result figures."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_svg import Axes, PALETTE, error_bar, nice_ticks, rect, save_svg, text
METHODS=["baseline","encoder_only","full"]
COLORS={"baseline":PALETTE["gray"],"encoder_only":PALETTE["blue"],"full":PALETTE["red"]}
LABELS={"en":{"baseline":"Diffusion QL","encoder_only":"+ Representation","full":"+ Representation + Priority","reward":"Episode reward","cost":"Safety cost"},"zh":{"baseline":"Diffusion QL","encoder_only":"+ 状态表征","full":"+ 状态表征与优先回放","reward":"回合奖励（Reward）","cost":"安全代价（Cost）"}}
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def draw(data,metric,ylabel,lang,out):
    vals=[float(data[m][metric]) for m in METHODS]; errs=[float(data[m].get(f"{metric}_std_episode",data[m].get(f"{metric}_std_evaluation_seed",0.0))) for m in METHODS]; ymax=max(1.0,max(v+e for v,e in zip(vals,errs))*1.10); W,H=1080,820; body=[]; ax=Axes(145,70,865,590,-.5,2.5,0,ymax); body+=ax.frame([0,1,2],nice_ticks(0,ymax,5),ylabel=ylabel,xfmt=lambda v:LABELS[lang][METHODS[int(v)]],yfmt=lambda v:f"{v:,.0f}" if metric=="reward" else f"{v:.1f}")
    for i,m in enumerate(METHODS):
        xx=ax.sx(i); yy=ax.sy(vals[i]); body.append(rect(xx-52,yy,104,ax.sy(0)-yy,COLORS[m])); body+=error_bar(xx,ax.sy(max(0,vals[i]-errs[i])),ax.sy(min(ymax,vals[i]+errs[i]))); body.append(text(xx,yy-13,f"{vals[i]:.0f}" if metric=="reward" else f"{vals[i]:.2f}",17,weight="bold"))
    save_svg(out,W,H,body)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--town03",required=True); p.add_argument("--language",choices=["en","zh"],default="zh"); p.add_argument("--output_dir",required=True); a=p.parse_args(); data=load(a.town03); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    for metric in ("reward","cost"): draw(data,metric,LABELS[a.language][metric],a.language,out/f"ch1_town03_{metric}_{a.language}.svg")
    print(out.resolve())
if __name__=="__main__": main()
