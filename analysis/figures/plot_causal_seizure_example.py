"""Create an SVG of the saved causal streaming prediction for ID16 Sz1."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRACE = ROOT / "scripts/trained_models/examples/ID16/ID16_outer-0_predictions.npz"
METRICS = ROOT / "scripts/trained_models/examples/ID16/ID16_outer-0_metrics.json"
OUTPUT = ROOT / "scripts/trained_models/examples/ID16/ID16_Sz1_causal_inference.svg"


def path_line(xs, ys):
    return "M " + " L ".join(f"{x:.2f} {y:.2f}" for x,y in zip(xs,ys)) if len(xs) else ""


def path_step(xs, ys):
    if not len(xs): return ""
    parts=[f"M {xs[0]:.2f} {ys[0]:.2f}"]
    for i in range(1,len(xs)):
        parts.append(f"H {xs[i]:.2f}")
        if ys[i] != ys[i-1]: parts.append(f"V {ys[i]:.2f}")
    return " ".join(parts)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions',type=Path,default=TRACE)
    ap.add_argument('--metrics',type=Path,default=METRICS)
    ap.add_argument('--output',type=Path,default=OUTPUT)
    ap.add_argument('--context-before',type=float,default=30.)
    ap.add_argument('--context-after',type=float,default=30.)
    a=ap.parse_args()
    with np.load(a.predictions,allow_pickle=False) as z:
        ep=z['endpoints'].astype(int); y=z['labels'].astype(int); pred=z['predictions'].astype(int)
        rates=z['rates'].astype(float); dt=float(z['dt']); win=int(z['window'])
    if not (len(ep)==len(y)==len(pred)==len(rates)) or rates.ndim!=2 or rates.shape[1]!=2:
        raise ValueError('Prediction trace arrays have inconsistent shapes.')
    pos=np.flatnonzero(y==1)
    if not len(pos): raise ValueError('No annotated seizure found in this trace.')
    onpos=int(pos[0]); zafter=np.flatnonzero(y[onpos:]==0)
    offpos=onpos+int(zafter[0]) if len(zafter) else len(y)
    onbin=int(ep[onpos]); offbin=int(ep[offpos]) if offpos<len(ep) else int(ep[-1]+1)
    onset=onbin*dt; offset=offbin*dt
    t=(ep+1)*dt # prediction availability timestamps
    hit=np.flatnonzero((ep>=onbin)&(ep<offbin)&(pred==1))
    latency=(ep[hit[0]]+1-onbin)*dt if len(hit) else None
    detected=t[hit[0]] if len(hit) else None
    xleft=max(float(t[0]),onset-a.context_before)
    xright=min(float(t[-1]),offset+a.context_after)
    keep=(t>=xleft)&(t<=xright)
    t=t[keep]; pred=pred[keep]; rates=rates[keep]
    m=json.loads(a.metrics.read_text()) if a.metrics.exists() else {}
    patient=m.get('patient','subject'); rec=m.get('test_recording',a.predictions.stem)
    seizure=rec.split('_')[1] if '_' in rec else rec
    f1=m.get('fold_f1'); f1s=f'fold F1 = {f1:.3f} · ' if f1 is not None else ''
    lats=f'first in-seizure detection = {latency:.1f} s' if latency is not None else 'no in-seizure detection'
    tau_s=float(m.get('tau_syn_s',.3)); tau_m=float(m.get('tau_mem_s',.2)); fold=int(m.get('outer_fold',0))

    W,H=1180,660; L,R=92,38; PW=W-L-R; yt,yh=130,180; yb,bh=380,180
    # Plot extent is clipped to the available prediction trace.
    xx=lambda v:L+(v-xleft)/(xright-xleft)*PW
    yc=lambda v:yt+yh*(1-v); yr=lambda v:yb+bh*(1-v)
    X=[xx(float(v)) for v in t]
    predpath=path_step(X,[yc(int(v)) for v in pred])
    p0=path_line(X,[yr(float(v)) for v in rates[:,0]])
    p1=path_line(X,[yr(float(v)) for v in rates[:,1]])
    ox,fx=xx(onset),xx(offset)
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="660" viewBox="0 0 1180 660">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#263746}.title{font-size:21px;font-weight:bold}.sub{font-size:12px;fill:#526476}.axis{font-size:11px}.leg{font-size:10px}</style>',
       f'<text x="590" y="31" text-anchor="middle" class="title">Causal preprocessing + streaming SNN inference on held-out seizure</text>',
       f'<text x="590" y="55" text-anchor="middle" class="sub">{escape(patient)} {escape(seizure)} · bio multiband · τsyn={tau_s:g} s · τmem={tau_m:g} s · outer fold {fold} · {f1s}{lats}</text>',
       f'<rect x="{ox:.2f}" y="{yt}" width="{fx-ox:.2f}" height="{yh}" fill="#f2b6b6" opacity=".4"/>',
       f'<rect x="{ox:.2f}" y="{yb}" width="{fx-ox:.2f}" height="{bh}" fill="#f2b6b6" opacity=".25"/>']
    for val,label in [(0,'Interictal'),(1,'Ictal')]:
        yy=yc(val); s += [f'<line x1="{L}" y1="{yy}" x2="{L+PW}" y2="{yy}" stroke="#d9e0e6"/>',f'<text x="{L-9}" y="{yy+4}" text-anchor="end" class="axis">{label}</text>']
    for val in [0,.5,1]:
        yy=yr(val); s += [f'<line x1="{L}" y1="{yy}" x2="{L+PW}" y2="{yy}" stroke="#d9e0e6"/>',f'<text x="{L-9}" y="{yy+4}" text-anchor="end" class="axis">{val:g}</text>']
    s += [f'<rect x="{L}" y="{yt}" width="{PW}" height="{yh}" fill="none" stroke="#98a8b5"/>',f'<rect x="{L}" y="{yb}" width="{PW}" height="{bh}" fill="none" stroke="#98a8b5"/>']
    tick=math.ceil(xleft/30)*30
    while tick<=xright:
        xk=xx(tick)
        s += [f'<line x1="{xk:.2f}" y1="{yt}" x2="{xk:.2f}" y2="{yt+yh}" stroke="#e6ebef"/>',f'<line x1="{xk:.2f}" y1="{yb}" x2="{xk:.2f}" y2="{yb+bh}" stroke="#e6ebef"/>',f'<text x="{xk:.2f}" y="{yb+bh+18}" text-anchor="middle" class="axis">{tick}</text>']
        tick+=30
    for xk,color,dash in [(ox,'#a33a3a','6 4')]+([(xx(detected),'#277a62','2 3')] if detected is not None else []):
        s.append(f'<line x1="{xk:.2f}" y1="{yt}" x2="{xk:.2f}" y2="{yb+bh}" stroke="{color}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
    s += [f'<path d="{predpath}" fill="none" stroke="#244b74" stroke-width="1.6"/>',f'<path d="{p0}" fill="none" stroke="#73879a" stroke-width="1.2"/>',f'<path d="{p1}" fill="none" stroke="#d17b32" stroke-width="1.2"/>',
          f'<text x="22" y="{yt+yh/2}" text-anchor="middle" class="axis" transform="rotate(-90 22 {yt+yh/2})">Predicted class</text>',
          f'<text x="22" y="{yb+bh/2}" text-anchor="middle" class="axis" transform="rotate(-90 22 {yb+bh/2})">Trailing {win*dt:g}-s output rate</text>',
          f'<text x="590" y="{yb+bh+46}" text-anchor="middle" class="axis">Time from recording start (s)</text>']
    # Compact legends.
    legends=[('#244b74','line','Streaming prediction'),('#f2b6b6','box','Annotated seizure'),('#a33a3a','dash','Onset'),('#277a62','dot','First in-seizure prediction')]
    xleg=150
    for col,kind,label in legends:
        if kind=='box': s.append(f'<rect x="{xleg}" y="83" width="17" height="12" fill="{col}" opacity=".6"/>')
        else: s.append(f'<line x1="{xleg}" y1="89" x2="{xleg+20}" y2="89" stroke="{col}" stroke-width="1.7" '+('stroke-dasharray="6 4"' if kind=='dash' else 'stroke-dasharray="2 3"' if kind=='dot' else '')+'/>')
        s.append(f'<text x="{xleg+25}" y="93" class="leg">{label}</text>'); xleg+=235
    s += [f'<line x1="{L+PW-260}" y1="{yb+16}" x2="{L+PW-238}" y2="{yb+16}" stroke="#73879a" stroke-width="1.5"/><text x="{L+PW-232}" y="{yb+20}" class="leg">Interictal rate</text>',
          f'<line x1="{L+PW-130}" y1="{yb+16}" x2="{L+PW-108}" y2="{yb+16}" stroke="#d17b32" stroke-width="1.5"/><text x="{L+PW-102}" y="{yb+20}" class="leg">Ictal rate</text>','</svg>']
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text('\n'.join(s),encoding='utf-8'); print(f'Saved {a.output}')

if __name__=='__main__': main()
