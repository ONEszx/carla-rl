"""Create a dependency-free SVG figure from formal Chapter-2 JSON results."""
from __future__ import annotations
import argparse, html, json
from pathlib import Path

LABELS={"original":"Original offline","fixed":"Fixed mixing","v4":"V4 + safe rollback"}
COLORS={"original":"#6b7280","fixed":"#f59e0b","v4":"#2563eb"}


def load(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def text(x,y,value,size=14,anchor="start",weight="normal"):
    return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="#111827">{html.escape(str(value))}</text>'

def panel(data,title,x0,y0,w,h):
    methods=["original","fixed","v4"]; costs=[data[m]["cost"] for m in methods]; rewards=[data[m]["reward"] for m in methods]
    xmin,xmax=0,max(costs)*1.18+.05; ymin,ymax=min(rewards)-80,max(rewards)+80
    def sx(v): return x0+65+(v-xmin)/(xmax-xmin)*(w-95)
    def sy(v): return y0+h-55-(v-ymin)/(ymax-ymin)*(h-100)
    out=[f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="8" fill="white" stroke="#d1d5db"/>',text(x0+w/2,y0+28,title,18,"middle","bold")]
    out += [f'<line x1="{x0+65}" y1="{y0+h-55}" x2="{x0+w-30}" y2="{y0+h-55}" stroke="#374151"/>',f'<line x1="{x0+65}" y1="{y0+45}" x2="{x0+65}" y2="{y0+h-55}" stroke="#374151"/>']
    out += [text(x0+w/2,y0+h-15,"Safety cost (lower is better)",13,"middle"),text(x0+10,y0+55,"Reward",13)]
    for m in methods:
        x,y=sx(data[m]['cost']),sy(data[m]['reward']); out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{COLORS[m]}"/>'); out.append(text(x+11,y-8,LABELS[m],12))
    out.append(text(x0+58,y0+h-48,"0",11,"end")); out.append(text(x0+58,y0+51,f"{ymax:.0f}",11,"end")); out.append(text(x0+58,y0+h-55,f"{ymin:.0f}",11,"end")); out.append(text(x0+w-30,y0+h-38,f"{xmax:.2f}",11,"middle"))
    return ''.join(out)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--town03',type=Path,required=True); ap.add_argument('--town10',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    t3,t10=load(a.town03),load(a.town10); width,height=1200,500
    body=panel(t3,'Town03 target adaptation',25,25,560,430)+panel(t10,'Town10 source retention',615,25,560,430)
    svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="#f9fafb"/><g font-family="Arial, sans-serif">{body}</g></svg>'
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(svg,encoding='utf-8'); print(a.output.resolve())
if __name__=='__main__': main()
