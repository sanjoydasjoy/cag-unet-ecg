"""Debug view: draw the digitized traces on a flattened sheet, above-first-pulse area blacked out. Stays private: real sheets.

  python scripts/trace_overlay.py out.jpg 4900 5024
"""
import sys,time
sys.path.insert(0,'src')
from pathlib import Path
import numpy as np, cv2
from ecgdig.imageio import read_rgb
from ecgdig.layout import read_layout
from ecgdig.trace import digitize,LEADS,LAYOUTS,FS
import os; USE_OED=os.environ.get('OED_MASK')=='1'; OED_CUT=int(os.environ.get('OED_CUT','40'))
out=sys.argv[1]; tiles=[]
for n in sys.argv[2:]:
    t0=time.time(); im=read_rgb(Path(f'../ECG CROPPED/IMG_{n}.jpg')); L=read_layout(im,ocr=False); mp=Path(f'private/oed_masks/IMG_{n}.png'); M=(np.asarray(cv2.imread(str(mp),0))>OED_CUT) if (USE_OED and mp.exists()) else None; D=digitize(im,L,M)
    print(n,L.layout,'unsure',L.layout_unsure,'pulses',len(L.pulses),'px',round(L.px_per_mm_x,2),round(L.px_per_mm_y,2),'rows',[round(b/im.shape[0],3) for b in D.baselines],D.flags,{k:round(v,3) for k,v in D.checks.items()},'%.0fs'%(time.time()-t0),flush=True)
    vis=im.copy(); h,w=im.shape[:2]
    x0=int(np.median([p.x_right for p in L.pulses]))+round(L.px_per_mm_x) if L.pulses else int(.05*w)
    pxs=L.px_per_mm_x*25; pxm=L.px_per_mm_y*10
    for slot in LAYOUTS[L.layout]['slots']:
        if slot.row>=len(D.baselines): continue
        s=D.signals[:,LEADS.index(slot.lead)]; idx=np.nonzero(np.isfinite(s))[0]
        if len(idx)==0: continue
        seg=s[idx]; xs=(x0+idx/FS*pxs).astype(int)
        ys=(D.baselines[slot.row]-(seg+D.offsets[slot.lead])*pxm).astype(int)
        for a,b,c,d in zip(xs[:-1],ys[:-1],xs[1:],ys[1:]): cv2.line(vis,(int(a),int(b)),(int(c),int(d)),(255,0,0),2)
    if D.rhythm is not None and len(D.baselines)==4:
        idx=np.nonzero(np.isfinite(D.rhythm))[0]; xs=(x0+idx/FS*pxs).astype(int); ys=(D.baselines[3]-(D.rhythm[idx]+float(np.median(0)))*pxm).astype(int)
        for a,b,c,d in zip(xs[:-1],ys[:-1],xs[1:],ys[1:]): cv2.line(vis,(int(a),int(b)),(int(c),int(d)),(0,0,255),2)
    vis[:max(int(.30*h), min([p.y_top for p in L.pulses], default=int(.30*h))-5)]=0
    vis[int(.945*h):]=0
    s=1500/w; tiles.append(cv2.resize(vis,(1500,round(h*s)),interpolation=cv2.INTER_AREA))
cv2.imwrite(out,cv2.cvtColor(np.vstack(tiles),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,88])
