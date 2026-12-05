"""Create four separate Chapter-2 held-out result figures."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from publication_svg import Axes,PALETTE,error_bar,nice_ticks,rect,save_svg,text
METHODS=["original","fixed","v4"]
COLORS={"original":PALETTE["gray"],"fixed":PALETTE["gold"],"v4":PALETTE["teal"]}
T={"en":{"original":"Original offline","fixed":"Fixed mixing","v4":"V4 decoupled adaptation","reward":"Episode reward","cost":"Safety cost"},"zh":{"original":"原始离线策略","fixed":"固定离线/在线混合","v4":"V4解耦适应","reward":"回合奖励（Reward）","cost":"安全代价（Cost）"}}
def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def draw(data,metric,ylabel,lang,out):
 vals=[float(data[m][metric]) for m in METHODS];errs=[float(data[m][f"{metric}_std_episode"]) for m in METHODS];ymax=max(v+e for v,e in zip(vals,errs))*1.10;W,H=1080,820;body=[];ax=Axes(145,70,865,590,-.5,2.5,0,ymax);body+=ax.frame([0,1,2],nice_ticks(0,ymax,5),ylabel=ylabel,xfmt=lambda v:T[lang][METHODS[int(v)]],yfmt=lambda v:f"{v:,.0f}" if metric=="reward" else f"{v:.1f}");bw=105
 for i,m in enumerate(METHODS):
  xx=ax.sx(i);yy=ax.sy(vals[i]);body.append(rect(xx-bw/2,yy,bw,ax.sy(0)-yy,COLORS[m]));body+=error_bar(xx,ax.sy(max(0,vals[i]-errs[i])),ax.sy(min(ymax,vals[i]+errs[i])));body.append(text(xx,yy-13,f"{vals[i]:.0f}" if metric=="reward" else f"{vals[i]:.2f}",17,weight="bold"))
 save_svg(out,W,H,body)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--town03",required=True);ap.add_argument("--town10",required=True);ap.add_argument("--language",choices=["en","zh"],default="zh");ap.add_argument("--output_dir",required=True);a=ap.parse_args();other,src=load(a.town03),load(a.town10);o=Path(a.output_dir);o.mkdir(parents=True,exist_ok=True)
 for domain,data in [("source_domain",src),("other_domain",other)]:
  for metric in ["reward","cost"]:draw(data,metric,T[a.language][metric],a.language,o/f"ch2_{domain}_{metric}_{a.language}.svg")
 print(o.resolve())
if __name__=="__main__":main()
