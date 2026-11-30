"""Dependency-free SVG for Chapter-2 component ablations on both maps."""
from __future__ import annotations
import argparse, html, json
from pathlib import Path
COLORS={'no_cost':'#a78bfa','no_novelty':'#f59e0b','no_decoupling':'#ef4444','v4':'#2563eb'}
LABELS={'no_cost':'No cost term','no_novelty':'No novelty','no_decoupling':'No decoupling','v4':'Full V4'}
def t(x,y,s,size=13,anchor='middle',weight='normal',fill='#0f172a'): return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{html.escape(str(s))}</text>'
def bars(parts,data,metric,x0,y0,w,h,title,fmt):
 ms=['no_cost','no_novelty','no_decoupling','v4']; vals=[data[m][metric] for m in ms]; vmax=max(vals)*1.16 or 1
 parts += [t(x0+w/2,y0-16,title,17,weight='bold'),f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="#64748b"/>']
 bw=68; gap=(w-4*bw)/5
 for i,(m,v) in enumerate(zip(ms,vals)):
  x=x0+gap+i*(bw+gap); bh=h*v/vmax; y=y0+h-bh
  parts += [f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="5" fill="{COLORS[m]}"/>',t(x+bw/2,y-7,fmt.format(v),12,weight='bold'),t(x+bw/2,y0+h+20,LABELS[m],10)]
def main():
 p=argparse.ArgumentParser(); p.add_argument('--town03',required=True); p.add_argument('--town10',required=True); p.add_argument('--output',required=True); a=p.parse_args(); d3=json.loads(Path(a.town03).read_text()); d10=json.loads(Path(a.town10).read_text())
 W,H=1280,800; parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>',t(W/2,36,'Chapter 2: V4 Component Ablations',25,weight='bold')]
 bars(parts,d3,'reward',60,100,540,240,'Town03 — Reward','{:.0f}'); bars(parts,d3,'cost',680,100,540,240,'Town03 — Cost','{:.2f}')
 bars(parts,d10,'reward',60,455,540,240,'Town10HD_Opt — Reward','{:.0f}'); bars(parts,d10,'cost',680,455,540,240,'Town10HD_Opt — Cost','{:.2f}')
 parts += [t(W/2,775,'3 training seeds × 3 evaluation seeds × 3 episodes = 27 episodes per method and map.',13,fill='#475569'),'</svg>']
 out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text('\n'.join(parts),encoding='utf-8'); print(out)
if __name__=='__main__': main()
