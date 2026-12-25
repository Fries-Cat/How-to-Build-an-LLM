"""Second edit, original audio time. Six labels refer to actual instances of the city."""
import astra_learn as old
from astra_learn import *
from astra_sky import city,atlas
from astra_inside_v2 import shade
from math import log
CUT=[87,90.84,94.68,98.52,102.36]
CUTS=[round(t*60) for t in CUT]
def survey_camera(t):
    h=e(FAR,81.24,t)
    wide=e(83.16,85.66,t)
    yaw=.54+.19*h+.17*wide+.013*(t-81.24)
    pitch=.45+.48*h+.27*wide+.035*sin((t-FAR)*.48)
    distance=1140+1270*h+340*e(81.24,83.16,t)+3060*wide+400*e(85.08,87,t)
    return rot(yaw,pitch),distance

def project(p,t):
    m,d=survey_camera(t)
    q=p@m
    k=1480/np.maximum(50,d+q[:,2])
    return q[:,:2]*k[:,None],k
@lru_cache(None)
def locations():
    c,size,bright,_,_=city()
    p,_=project(c,81.92)
    cost=np.linalg.norm(p[None,:,:]-np.array([[a,b] for _,a,b,_,_ in DATA])[:,None,:],axis=2)
    return np.argmin(cost,axis=1)

def sky(t,cx,cy,amp,motion=None):
    fade=e(FAR+.12,FAR+.68,t)
    if not fade:return
    origin=np.array([cx,cy])
    c,r,b,dust,tag=city()
    # The named samples are ordinary entries, sorted and drawn exactly once.
    ids=locations()
    projection=motion.project if motion else project
    p,k=projection(c,t)
    xy=p+origin
    wide=e(83.16,85.66,t)
    ksize=r.copy()
    ksize[ids]+=((51-r[ids])*(1-wide))
    radius=k*ksize
    length=np.linalg.norm(p,axis=1)
    visible=(xy[:,0]>-110)&(xy[:,0]<2030)&(xy[:,1]>-110)&(xy[:,1]<1190)&(length>105)&(k<2.55)
    stars,ks=projection(dust,t)
    stars+=origin
    keep=(stars[:,0]>0)&(stars[:,0]<1920)&(stars[:,1]>0)&(stars[:,1]<1080)&(ks<1.25)
    batch(pairs(stars[keep]),1.8,C,.50*fade)
    if motion:visible &= length>motion.size*1.45
    order=np.flatnonzero(visible)
    order=order[np.argsort(k[order])]
    img,rects=atlas()
    coords=xy[order]-radius[order,None]*1.92
    xforms=[sk.RSXform.Make(s,0,x,y) for (x,y),s in zip(coords.tolist(),(radius[order]/25).tolist())]
    # Their surface treatment belongs to the same palette as the surrounding data.
    shades=b.copy()
    shades[ids]=4
    tex=[rects[i] for i in shades[order]]
    g.cv.drawAtlas(img,xforms,tex,[],sk.BlendMode.kModulate,
        sk.SamplingOptions(sk.FilterMode.kLinear),None,paint(W,fade*(.89-.22*wide)))
    glow(cx,cy,320,0x040918,.93*fade)
    if motion:motion.dim()
    a=e(80.22,80.95,t)*(1-e(83.16,84.19,t))
    if a>0:
        for i,idx in enumerate(ids):
            x,y=xy[idx]
            y+=radius[idx]*1.59+27
            label=('Wikipedia','GitHub','Books','arXiv','Amazon Reviews','Common Crawl')[i]
            with tr(x,y):
                g.cv.scale(1,.33)
                glow(0,0,203,BG,a)
                glow(0,0,155,BG,a)
            text(label,x,y,34-7*wide,ICE,510,a)
    if t>=81.24:
        active=(tag<.046)&(np.linalg.norm(c[:,[0,2]],axis=1)<4700)&(np.linalg.norm(c[:,[0,2]],axis=1)>1000)
        active[ids]=True
        root=xy[active]
        focus=np.isin(np.flatnonzero(active),ids)
        v=p[active]
        phase=tag[active,None]/.046
        phase[focus,0]=np.arange(6)*.073
        ends=origin+v*82/np.linalg.norm(v,axis=1,keepdims=True)
        if motion:ends=motion.sinks(v,origin,ends)
        delta=v[:,::-1]*[1,-1]*(phase-.5)*.65
        def along(progress):
            return root*(1-progress)+progress*ends+delta*progress*(1-progress)
        start=82.2+phase*3.6
        start[focus]-=.96
        f=np.clip((t-start)/(JOIN-start),0,1)
        seg=np.array([along(f*i/14) for i in range(15)])
        lines(np.stack((seg[1:],seg[:-1]),axis=2),1.23,BLUE,.39)
        heads=along(f)
        batch(pairs(heads[f[:,0]>0]),3.2,ICE,.9)
        for i in np.flatnonzero(focus&(f[:,0]>0)):
            glowline(pairs(seg[:,i]),2.2,.9-.49*wide)
            beam(*heads[i],5.8-3.2*wide)
        if motion:motion.rush(along,phase,focus,f)
        glow(cx,cy,310,B,.28*e(85,87,t))
    shade(0,779,0,1010,BG,.97*e(80,81,t))
    if motion:motion.legend()
    elif t<JOIN:caption('训练数据示例','从书籍、网页和代码中提取文本',e(80.2,81,t))
def caption(label,sub,a=1):
    text(label,960,919,52,W,530,a)
    text(sub,960,995,34,ICE,450,a)
def frame(t):
    n=round(t*60)
    if n<round(FAR*60):return old.frame(t)
    t=n/60
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    low,amp=envelope()[n]
    z=e(FAR,81.84,t)
    background(t,z,amp)
    if n<CUTS[0]:
        cy=436+z*39
        sky(t,960,cy,amp)
        model(t,960,cy,149-48*z-40*e(83.16,85.66,t),low,amp,z)
        if t<FAR+.35:writing(t)
    else:
        from astra_string_shots import sequence
        scene=max(i for i,at in enumerate(CUTS) if n>=at)
        sequence(scene,(n-CUTS[scene])/60,low,amp)
    return np.asarray(surface.makeImageSnapshot())
