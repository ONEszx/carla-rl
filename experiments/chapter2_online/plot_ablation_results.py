"""Create Town03-only Chapter-2 component-ablation figures."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_svg import Axes, PALETTE, error_bar, nice_ticks, rect, save_svg, text
METHODS=["no_cost","no_novelty","no_decoupling","v4"]
COLORS={"no_cost":PALETTE["purple"],"no_novelty":PALETTE["gold"],"no_decoupling":PALETTE["gray"],"v4":PALETTE["teal"]}
LABELS={"en":{"no_cost":"w/o cost term","no_novelty":"w/o novelty","no_decoupling":"w/o decoupling","v4":"Full method","reward":"Episode reward","cost":"Safety cost"},"zh":{"no_cost":"移除代价项","no_novelty":"移除新颖度项","no_decoupling":"移除解耦","v4":"完整方法","reward":"回合奖励（Reward）","cost":"安全代价（Cost）"}}
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def draw(data,metric,ylabel,lang,out):
    vals=[float(data[m][metric]) for m in METHODS]; errs=[float(data[m].get(f"{metric}_std_train_seed",data[m].get(f"{metric}_std_episode",0.0))) for m in METHODS]; ymax=max(1.0,max(v+e for v,e in zip(vals,errs))*1.10); W,H=1180,820; body=[]; ax=Axes(145,70,965,590,-.5,3.5,0,ymax); body+=ax.frame([0,1,2,3],nice_ticks(0,ymax,5),ylabel=ylabel,xfmt=lambda v:LABELS[lang][METHODS[int(v)]],yfmt=lambda v:f"{v:,.0f}" if metric=="reward" else f"{v:.1f}")
    for i,m in enumerate(METHODS):
        xx=ax.sx(i); yy=ax.sy(vals[i]); body.append(rect(xx-50,yy,100,ax.sy(0)-yy,COLORS[m])); body+=error_bar(xx,ax.sy(max(0,vals[i]-errs[i])),ax.sy(min(ymax,vals[i]+errs[i]))); body.append(text(xx,yy-13,f"{vals[i]:.0f}" if metric=="reward" else f"{vals[i]:.2f}",16,weight="bold"))
    save_svg(out,W,H,body)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--town03",required=True); p.add_argument("--language",choices=["en","zh"],default="zh"); p.add_argument("--output_dir",required=True); a=p.parse_args(); data=load(a.town03); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    for metric in ("reward","cost"): draw(data,metric,LABELS[a.language][metric],a.language,out/f"ch2_town03_ablation_{metric}_{a.language}.svg")
    print(out.resolve())
if __name__=="__main__": main()
