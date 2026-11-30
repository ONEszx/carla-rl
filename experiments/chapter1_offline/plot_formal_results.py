"""Create a dependency-free SVG for the formal Chapter-1 results."""
from __future__ import annotations
import argparse, html, json, re
from pathlib import Path

COLORS = {"baseline":"#94a3b8", "encoder_only":"#38bdf8", "full":"#22c55e"}
LABELS = {"baseline":"Diffusion QL", "encoder_only":"+ Representation", "full":"+ Representation + Priority"}

def esc(x): return html.escape(str(x))
def rect(x,y,w,h,fill,extra=""): return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" {extra}/>'
def text(x,y,s,size=14,anchor="middle",weight="normal",fill="#0f172a"): return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{esc(s)}</text>'

def panel_bars(data, metric, x0, y0, width, height, title, fmt):
    methods=["baseline","encoder_only","full"]; vals=[data[m][metric] for m in methods]; vmax=max(vals)*1.16 or 1
    parts=[text(x0+width/2,y0-18,title,18,weight="bold"), f'<line x1="{x0}" y1="{y0+height}" x2="{x0+width}" y2="{y0+height}" stroke="#64748b"/>']
    bw=70; gap=(width-3*bw)/4
    for i,(m,v) in enumerate(zip(methods,vals)):
        x=x0+gap+i*(bw+gap); h=height*v/vmax; y=y0+height-h
        parts += [rect(x,y,bw,h,COLORS[m], 'rx="5"'), text(x+bw/2,y-8,fmt.format(v),13,weight="bold"), text(x+bw/2,y0+height+22,LABELS[m],11)]
    return parts

def main():
    p=argparse.ArgumentParser(); p.add_argument("--town10",required=True); p.add_argument("--town03",required=True); p.add_argument("--representation_log"); p.add_argument("--output",required=True); a=p.parse_args()
    t10=json.loads(Path(a.town10).read_text()); t03=json.loads(Path(a.town03).read_text())
    W,H=1280,820; parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',rect(0,0,W,H,"#ffffff"),text(W/2,36,"Chapter 1: Offline RL Formal Results",25,weight="bold")]
    parts += panel_bars(t10,"reward",70,100,520,250,"Town10HD_Opt — Reward","{:.1f}")
    parts += panel_bars(t10,"cost",690,100,520,250,"Town10HD_Opt — Cost (lower is better)","{:.2f}")
    parts += panel_bars(t03,"reward",70,455,520,250,"Town03 — Cross-map Reward","{:.1f}")
    parts += panel_bars(t03,"cost",690,455,520,250,"Town03 — Cross-map Cost (lower is better)","{:.2f}")
    parts += [text(W/2,790,"Mean over 3 evaluation seeds × 3 episodes; one trained checkpoint per method (training seed 0).",14,fill="#475569"),'</svg>']
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text("\n".join(parts),encoding="utf-8"); print(out)
if __name__=="__main__": main()
