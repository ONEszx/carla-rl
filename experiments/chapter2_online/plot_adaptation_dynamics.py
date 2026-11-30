"""Plot Chapter-2 collection-time adaptation dynamics from saved NPZ histories.

These curves are diagnostics from the adaptation interaction, not held-out policy evaluation.
"""
from __future__ import annotations
import argparse, html, json
from pathlib import Path
import numpy as np

COLORS={"fixed":"#f59e0b","v4":"#2563eb"}; LABELS={"fixed":"Fixed mixing","v4":"V4 active + decoupled"}
def text(x,y,s,size=14,anchor="middle",weight="normal",fill="#0f172a"): return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{fill}">{html.escape(str(s))}</text>'
def line(points,color,width=3,dash=""): return f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in points)}" fill="none" stroke="{color}" stroke-width="{width}" {dash}/>'

def load(files):
    runs=[]
    for f in files:
        d=np.load(f); runs.append({k:np.asarray(d[k],dtype=float) for k in d.files})
    n=min(len(r["epoch"]) for r in runs); keys=["epoch","reward","cost","offline_ratio","key_retention_rate"]
    return {k:{"mean":np.mean([r[k][:n] for r in runs],0).tolist(),"std":np.std([r[k][:n] for r in runs],0,ddof=1).tolist()} for k in keys}

def plot_panel(parts, curves, metric, x0,y0,w,h,title,ylabel):
    vals=[v for c in curves.values() for v in c[metric]["mean"]]; lo=min(0,min(vals)); hi=max(vals); pad=(hi-lo)*.12 or 1; lo-=pad; hi+=pad
    parts += [text(x0+w/2,y0-16,title,17,weight="bold"),f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="#64748b"/>',f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="#64748b"/>',text(x0-45,y0+h/2,ylabel,12)]
    for name,c in curves.items():
        ys=c[metric]["mean"]; n=len(ys); pts=[(x0+i*w/max(1,n-1),y0+h-(v-lo)/(hi-lo)*h) for i,v in enumerate(ys)]; parts.append(line(pts,COLORS[name]));
        for x,y in pts: parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{COLORS[name]}"/>')
    parts += [text(x0,y0+h+20,"200",11),text(x0+w,y0+h+20,str(200*len(next(iter(curves.values()))[metric]["mean"])),11),text(x0+w/2,y0+h+38,"Cumulative target-domain interactions",12),text(x0-8,y0+h+4,f"{lo:.1f}",10,anchor="end"),text(x0-8,y0+4,f"{hi:.1f}",10,anchor="end")]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--fixed",nargs="+",required=True); p.add_argument("--v4",nargs="+",required=True); p.add_argument("--output_prefix",required=True); a=p.parse_args()
    curves={"fixed":load(a.fixed),"v4":load(a.v4)}; out=Path(a.output_prefix); out.parent.mkdir(parents=True,exist_ok=True); out.with_suffix('.json').write_text(json.dumps(curves,indent=2),encoding='utf-8')
    W,H=1200,760; parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="100%" height="100%" fill="white"/>',text(W/2,35,"Chapter 2: Adaptation Dynamics (collection-time diagnostics)",24,weight="bold")]
    plot_panel(parts,curves,"reward",80,100,470,230,"Target-domain collection reward","Reward")
    plot_panel(parts,curves,"cost",680,100,470,230,"Target-domain collection cost","Cost")
    plot_panel(parts,curves,"offline_ratio",80,450,470,190,"Adaptive offline replay ratio","Ratio")
    plot_panel(parts,curves,"key_retention_rate",680,450,470,190,"Key-transition retention rate","Rate")
    for i,n in enumerate(["fixed","v4"]): parts += [f'<line x1="{430+i*230}" y1="70" x2="{465+i*230}" y2="70" stroke="{COLORS[n]}" stroke-width="4"/>',text(475+i*230,75,LABELS[n],13,anchor="start")]
    parts += [text(W/2,730,"Mean across training seeds 0/1/2. Curves are used for sample-efficiency diagnostics and checkpoint selection only.",13,fill="#475569"),'</svg>']; out.with_suffix('.svg').write_text('\n'.join(parts),encoding='utf-8'); print(out.with_suffix('.svg'))
if __name__=='__main__': main()
