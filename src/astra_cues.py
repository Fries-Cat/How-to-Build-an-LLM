"""Action resolves at release. Camera travel follows the quieter accompaniment."""
from functools import lru_cache
from pathlib import Path
from astra_inside_v2 import (first,sec,LOCK,RANK,START,END,WIDE,ON,
       np,g,sk,e,u,fast,mix,glow,text,txt,line,beam,box,dot,exp,sin,cos,pi,C,B,BG,W,D,
       ICE,INK,flash,glowline,clamp,shade,color,poly,pairs)
import astra_inside_v2 as recut
tr=g.tr
A=sec(25.56)
A_STOP=sec(26.52)
SPLIT=sec(29.40)
LINK=sec(31.32)
P=sec(33.24)
LEVELS=np.full(57*60,.55)
def music_motion(stereo):
    # Weight the mids so the continuous sub-bass does not mask quieter accents.
    frames=stereo.reshape(2,-1,735)
    bins=np.fft.rfftfreq(735,1/44100)
    spectrum=np.mean(abs(np.fft.rfft(frames*np.hanning(735)))**2,axis=0)
    weights=np.interp(bins,[0,180,480,5000,12000],[.045,.08,.85,1,.45])
    energy=(spectrum*weights).sum(axis=1)
    ref=np.percentile(energy[round(A*60):round(END*60)],95)
    level=np.sqrt(np.clip(energy/max(ref,1e-12),0,1))
    win=np.hanning(19)
    LEVELS[:]=np.convolve(level,win/win.sum(),mode='same')
    envelope.cache_clear()
@lru_cache(None)
def envelope():
    levels=LEVELS
    return levels,np.cumsum(levels**1.65)
def volume(t):
    return float(envelope()[0][round(60*t)])
def travel(start,end,t):
    # Integrate smoothed gain to vary camera speed without jitter.
    d=envelope()[1]
    i,j,k=(round(x*60) for x in (start,end,min(end,max(t,start))))
    return float((d[k]-d[i])/(d[j]-d[i])) if d[j]>d[i] else u(start,end,t)
def beat(t,origin):
    i=int((t-origin+.009)/.48)
    while sec(origin+i*.48)>t+.00001:i-=1
    dt=max(0,t-sec(origin+i*.48))
    return i,(1-u(0,.27,dt))**3
def layers(t):
    # Layer spacing stops at A_STOP. The camera continues orbiting.
    after=travel(A_STOP,SPLIT,t)
    dt=min(A_STOP,t)-A+1.28*after
    f=1-(1-u(A,A_STOP,t))**2.25
    amount=.38+.62*f
    yaw=.70+.42*f+.24*after
    scale=.93+.13*f
    dest=clamp(.09+.91*f)
    glow(960,430,810,0x304d8a,.14+.15*volume(t))
    with tr(960,430,scale):
        first.stack(dt,amount,dest,yaw)
        if t>=27:
            j,hit=beat(t,27)
            if hit:
                # Project the illuminated cross-section exactly as in the base stack.
                pitch=.161+.047*sin(1.6*dt)
                z=(((2*j+1)%12)/11-.5)*1110
                def project(x,y):
                    z1=z*cos(yaw)-x*sin(yaw)
                    s=2350/(2350+z1*cos(pitch)-y*sin(pitch))
                    return ((x*cos(yaw)+z*sin(yaw))*s,(y*cos(pitch)+z1*sin(pitch))*s)
                corners=[project(x,y) for x,y in [(-162,-208),(162,-208),(162,208),(-162,208)]]
                poly(corners,B,.215*hit)
                line(corners+corners[:1],W,3,hit)
                for v in range(-3,4):beam(*project(0,416*v*.116),5.5,hit)
    first.heading('Transformer','结合上下文，更新每个 token 的表示',1,dt)
    if dt<.17:flash(960,430,1-e(.0,.17,dt),1.73)
def tokens(t):
    drift=travel(SPLIT,P,t)
    scale=.977+.06*drift
    with tr(960+17-34*drift,510,scale),tr(-960,-510):
        token_drawing(t)
    if t<LINK:
        text('把问题拆成 6 个 token',960,835,46,W,490)
    else:
        text('自注意力',960,824,54,W,550)
        text('连线越粗，“模型”就越关注那个位置。',960,909,36,D,440)
        txt('权重示意',1600,152,24,D,420)
def token_drawing(t):
    split=t<LINK
    x=[305,567,829,1063,1297,1531]
    f=.66+.34*fast(t,SPLIT,.42)
    y=mix(488,602,f)
    glow(1140,507,754,0x3356a5,.14)
    j,hit=beat(t,29.40 if split else 31.32)
    if not split:
        for i,w in enumerate([.08,.32,.07,.38,.15]):
            dest=(x[4]-57+28*i,y-72)
            start=(x[i],y-72)
            h=100+(4-i)*97
            pts=(start,(start[0],y-h-70),(dest[0],y-h-70),dest)
            if i==4:pts=(start,(x[i]-22,y-267),(x[i]+161,y-238),dest)
            first.arc(pts,1,C,1.5+11*w,.34+1.45*w)
            dt=t-sec(31.32+.48*j)
            v=.05+.95*e(0,.38,dt)
            if v<1:
                beam(*first.cubic(*pts,v),4+8*w,1-e(.34,.389,dt))
    offset=960-len(g.Q)*41
    for i,word in enumerate(first.PROMPT):
        w=82*len(word)
        center=mix(offset+w*.5,x[i],f)
        offset+=w
        aw=(205 if len(word)>1 else 151)
        selected=i==4 and not split
        accent=hit if split and i in [(0,1),(2,),(3,4),(5,)][j%4] else 0
        box(center-aw/2,y-67,aw,134,12,0x0c1016)
        box(center-aw/2,y-67,aw,134,12,C if selected or accent>.06 else 0x404a60,1,2.2)
        if selected or accent:box(center-aw/2,y-67,aw,134,12,B,.24+.11*hit if selected else .25*accent)
        text(word,center+(20 if i==5 else 0),y-3,66-5*f,C if selected else W,480)
def frame(t):
    t=sec(t)
    if t<A or t>=START:return recut.frame(t)
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    if t<SPLIT:layers(t)
    elif t<P:tokens(t)
    else:
        # Retain the original small-scale panorama, sampling chart and typography.
        if t<37.21:
            # Start on visible bars, then match the original motion after one second.
            chart_t=t+.31*(1-e(P,P+.96,t))
            with g.layer(1-e(36.86,37.21,t)):first.prediction(chart_t)
        if t>=37.03:first.sample(t)
    return np.asarray(surface.makeImageSnapshot())
