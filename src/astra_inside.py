"""Astra, second shot. Absolute time follows the supplied track."""
from pathlib import Path
import numpy as np
from math import sin,cos,tau,pi,exp,sqrt
from functools import lru_cache
import astra as g
from astra import sk,txt,paint,dot,box,line,tr,glow,layer,e,u,mix,clamp,color
BG=0x08090a
W=0xf4f6fa
C=0x91b6ff
B=0x5188ff
D=0xa3abbc
G=0x333c4d
# Individually tokenized turns from the local Qwen tokenizer, without wrappers.
PROMPT=['如何','构建','一个','大','模型','？']
REPLY=['那就','拆','开','我','吧','。','我们','从','零','开始','，','再造','一个','我','。']
TIMES=[39.72,42.84,44.76,46.2,47.64,48.6]+[49.56+.48*i for i in range(9)]
def fast(t,a,l):return 1-(1-u(a,a+l,t))**3
def text(s,x,y,sz,ink=W,b=470,a=1):
    if a>0:txt(s,x,y,sz,ink,b,True,a)
def path(p,c,w,a=1):
    if a>0:g.cv.drawPath(p,paint(c,a,w))
def beam(x,y,r,a=1):
    if a<=.001:return
    glow(x,y,r*4.4,B,a*.55)
    dot(x,y,r,C,a)
    dot(x,y,r*.57,W,a)
def heading(title,sub,a,t):
    if a<=0:return
    y=824+16*(1-a)
    text(title,960,y,67,W,570,a)
    text(sub,960,y+90,38,D,430,a)
def dense(pts,w,c,a):
    if a<=0 or not len(pts):return
    g.cv.drawPoints(sk.Canvas.kPoints_PointMode,pts,paint(c,a,w))
def poly(pts,c,alpha):
    g.cv.drawPath(g.path(pts).close(),paint(c,alpha))
def span(p,q,f):return (mix(p[0],q[0],f),mix(p[1],q[1],f))
def cubic(p,q,r,s,v):
    return span(span(span(p,q,v),span(q,r,v),v),span(span(q,r,v),span(r,s,v),v),v)
def arc(points,f,col,width,alpha):
    if f<=0 or alpha<=0:return
    p,q,r,s=points
    a=span(p,q,f);b=span(q,r,f);c=span(r,s,f)
    end=cubic(p,q,r,s,f)
    crv=sk.Path().moveTo(*p).cubicTo(*a,*span(a,b,f),*end)
    path(crv,col,width,alpha)
def shard(x,y,t,w=12):
    line([(x-w,y),(x+w,y)],C,1.35,t)
    line([(x,y-w),(x,y+w)],C,1.35,t)
def stack(t,amount,travel,yaw,mini=False,hero=0):
    # Each plane is projected in world space, with the data traversing the depth axis.
    N=8 if mini else 12
    width,height=(190,269) if mini else (324,416)
    length=480 if mini else 1110
    pitch=.161+.047*sin(1.6*t)
    cy,sy=cos(yaw),sin(yaw)
    cp,sp=cos(pitch),sin(pitch)
    def project(x,y,z):
        z1=z*cy-x*sy
        scale=2350/(2350+z1*cp-y*sp)
        return ((x*cy+z*sy)*scale,(y*cp+z1*sp)*scale)
    def plane(i):return ((i/(N-1))-.5)*length*amount
    def pt(i,f,h):
        return project(width*f,height*h,plane(i))
    # A bundle of residual streams with a moving front.
    for j in range(7):
        h=(j-3)*.116
        p,q=pt(0,0,h),pt(N-1,0,h)
        line([p,q],C,1.2,.22*amount)
        k=clamp(travel*1.18-.025*j)
        line([span(p,q,max(0,k-.29)),span(p,q,k)],C,1.8,.67*amount)
    for i in reversed(range(N)):
        s=i/(N-1)
        alpha=1 if i==N//2 else clamp(amount*4)
        if alpha<.01:continue
        amp=exp(-((travel*1.15-.07-s)/.115)**2)
        selected=hero if i==N//2 else 0
        pts=[pt(i,x,y) for x,y in ((-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5))]
        poly(pts,0x121d33,alpha*.47)
        if amp>.05 or selected:poly(pts,B,alpha*(amp*.21+selected*.12))
        line(pts+pts[:1],C,1.6,alpha*(.55+.45*amp))
        if i in (0,N//2,N-1):line(pts+pts[:1],W,2.0,alpha*.88)
        for j in range(1,6):
            f=j/6-.5
            line([pt(i,f,-.5),pt(i,f,.5)],C,1,.17*alpha)
            line([pt(i,-.5,f),pt(i,.5,f)],C,1,.17*alpha)
        dots=[pt(i,xx/12,yy/12) for xx in range(-5,6) for yy in range(-5,6)]
        dense(dots,2.1+amp*1.4,C,alpha*(.4+amp*.52))
        if not mini:
            for p in pts:dot(*p,2.55,C,alpha*.87)
        for j in range(7):
            h=(j-3)*.116
            dot(*pt(i,0,h),2+amp*4,W,alpha*(.27+amp*.68))
    if 0<travel<1:
        for j in range(7):
            k=clamp(travel*1.18-.025*j)
            beam(*project(0,height*(j-3)*.116,(k-.5)*length*amount),4.2,.8)
def transform(t):
    dt=t-25.56
    a=fast(dt,0,.32)
    opening=e(.12,1.85,dt)
    close=e(29.02,29.53,t)
    y=mix(430,525,close)
    glow(960,y,810,0x304d8a,.22*a)
    with tr(960,y,.84+.16*a+.04*dt+close*1.4):
        stack(dt,opening,(dt*.535)%1,.04+1.045*fast(dt,0,2.75)+.142*sin(dt*1.5),False,close)
    heading('Transformer','让每个 token 融入上下文信息',fast(dt,.27,.56)*(1-close),dt)
    if dt<.23:
        with tr(960,430):box(-164,-210,328,420,1,W,(1-e(.01,.21,dt))*.45)
def attention(t):
    x=[305,567,829,1063,1297,1531]
    split=e(29.54,30.50,t)
    pick=e(30.92,31.38,t)
    y=mix(469,602,split)
    glow(1140,507,754,0x3356a5,.14)
    # Causal attention over preceding positions and the position itself.
    if pick>0:
        for j,w in enumerate([.08,.32,.07,.38,.15]):
            dest=(x[4]-57+28*j,y-72)
            start=(x[j],y-72)
            if j<4:
                h=100+(4-j)*97
                pts=(start,(start[0],y-h-70),(dest[0],y-h-70),dest)
            else:pts=(start,(x[j]-22,y-267),(x[j]+161,y-238),dest)
            prog=fast(t,31.15+.065*j,.68)
            arc(pts,prog,C,1.5+11*w,.32+1.45*w)
            if 0<prog<1:beam(*cubic(*pts,prog),5,1)
            if prog>.72:
                for b in range(2):
                    v=((t-31.55)*.89+.21*j+b*.5)%1
                    beam(*cubic(*pts,v),3.3+w*7,sin(pi*v)**.44)
    offset=960-len(g.Q)*41
    for j,word in enumerate(PROMPT):
        w=82*len(word)
        cx=mix(offset+w*.5,x[j],split)
        offset+=w
        aw=(205 if len(word)>1 else 151)
        if split:
            box(cx-aw/2,y-67,aw,134,12,0x0c1016,split)
            box(cx-aw/2,y-67,aw,134,12,C if j==4 else G,split,2.2)
            if j==4:box(cx-aw/2,y-67,aw,134,12,B,pick*.24)
        text(word,cx+(20 if j==5 else 0),y-3,82-21*split,C if j==4 and pick>.5 else W,480)
    if pick<1:
        text('把问题拆成 6 个 token',960,835,44,W,470,(1-pick)*fast(t,29.48,.38))
    if pick:
        text('自注意力',960,824,54,W,550,pick)
        text('连线越粗，“模型”就越关注那个位置。',960,909,36,D,440,pick)
        txt('权重示意',1600,152,24,D,420,a=pick)
@lru_cache(None)
def bars():
    rng=np.random.default_rng(32)
    z=np.arange(144)
    # A vocabulary panorama. The ranks are deliberately scattered.
    p=.028+rng.random(len(z))**3*.22
    p+=.22*(np.sin(z*.134)+1)/2
    for j,h in [(33,.63),(102,.79),(56,1),(85,.67),(124,.48)]:p[j]=h
    return p
def prediction(t):
    dt=t-33.24
    glow(940,480,820,0x274b9c,.26)
    spread=fast(dt,.0,.85)
    yaw=.40-.205*dt
    for j in range(8,-1,-1):
        depth=j/8
        scale=1/(1+depth*.57)
        base=676-157*depth
        pts=[]
        for i,h in enumerate(bars()):
            f=i/143
            x=(f-.5)*1455*spread
            xx=960+(x+yaw*800*depth)*scale
            yy=base+x*yaw*.135
            amp=fast(dt,.035*j+.45*abs(f-.5),.82)
            v=.19+.66*abs(sin(f*10+j*.64+.77*dt))**2
            hh=(h if j==0 else (.23+.76*h)*v)*scale*505*amp
            pts.append((xx,yy))
            if hh<1:continue
            glowbar=(i in (33,56,85,102,124) and j==0)
            line([(xx,yy),(xx,yy-hh)],W if glowbar else C,4.5*scale,(1-.081*j)*(.97 if glowbar else .48))
            if glowbar:beam(xx,yy-hh,5.3)
            elif j==0:dot(xx,yy-hh,2.5,C)
        line([pts[0],pts[-1]],C,1.7,.6-j*.055)
    heading('预测下一个 token','把候选 token 的得分转换成概率',fast(dt,.21,.46),t)
def sample(t):
    q=fast(t,37.03,.58)
    select=float(t>=39)
    clear=e(40.26,40.94,t)
    text('按概率采样',960,178,57,W,530,q*(1-clear))
    text('示例概率',960,254,30,D,400,q*(1-clear))
    words=['那就','我','好','要','其他']
    weights=[42,26,16,8,8]
    for j,(word,p) in enumerate(zip(words,weights)):
        y=373+j*113
        f=fast(t,37.03+j*.09,.55)
        if f<=0:continue
        a=f*(1-clear)*(1-(.76*select if j!=0 else 0))
        text(word,428,y,47,C if j==0 and select else W,500,a*(1-select if j==0 else 1))
        box(558,y-12,815,24,8,0x1a202c,a)
        box(558,y-12,815*f*p/42,24,8,C if j==0 else 0x6487cf,a)
        txt(f'{p}%',1440,y,43,W,470,a=a)
    if t>=38.20 and clear<1:
        k=u(38.20,39,t)
        yy=373+113*(0 if select else max(1,round(4*(1-k)**1.2)))
        beam(293,yy,8,(1-clear)*fast(t,38.20,.05))
    if select:
        text('那就',mix(428,960,clear),mix(373,501,clear),47+49*clear,C,530,select)


def diagram(t):
    a=e(40.92,41.38,t)
    vanish=e(48.31,49.28,t)
    if vanish>=1:return
    n=max(j for j,stamp in enumerate(TIMES) if t>=stamp)
    start=max(40.92,TIMES[n])
    finish=TIMES[n+1]
    phase=u(start,finish,t)
    front=e(.05,.59,phase)
    loop=e(.55,.965,phase)
    with tr(960,442,(.88+.12*a)*(1-.30*vanish)),tr(-960,-442),layer(a*(1-vanish)):
        glow(592,410,480,0x214998,.24)
        with tr(564,375,1.01):
            stack(t*.56,1,front,1.01+.06*sin(2*t),True)
        text('Transformer',578,135,38,W,520)
        text('预测与采样',1332,135,37,W,520)
        line([(820,375),(1010,375)],C,2,.67)
        line([(997,363),(1010,375),(997,387)],C,2,.67)
        if .32<phase<.65:beam(mix(820,1010,e(.32,.65,phase)),375,6)
        for j in range(38):
            x=1067+j*14
            h=47+100*(.5+.5*cos(j*.403+3.51*n+3*phase))*abs(cos(j*1.2345))**2
            chosen=(n*11+18)%28+6
            c=j==chosen
            if c:h=261
            yy=489-h*(.45+.55*fast(phase,.24,.32))
            line([(x,489),(x,yy)],W if c else C,6,1 if c else .5)
            if c and phase>.45:
                beam(x,yy,6,fast(phase,.45,.08))
        line([(1052,492),(1600,492)],C,1.8)
        # Bottom return edge feeds the sampled token into the next pass.
        p0=(1319,531);p1=(1319,747);p2=(563,747);p3=(563,556)
        pts=(p0,p1,p2,p3)
        arc(pts,1,C,2,.47)
        line([(552,570),(563,556),(574,570)],C,2,.84)
        if loop>0:
            arc(pts,loop,C,3.5,1)
            xx,yy=cubic(*pts,loop)
            dot(xx,yy,43,BG)
            dot(xx,yy,41,C,1,1.8)
            text(REPLY[n+1],xx+(9 if REPLY[n+1]=='。' else 0),yy,39,C,550)
        text('接上新 token，再预测下一个',960,967,35,D,450)
def typed(t):
    merge=e(48.45,49.46,t)
    appear=e(40.92,41.63,t)
    y=mix(mix(501,830,appear),472,merge)
    for r,(i0,i1) in enumerate([(0,6),(6,len(TIMES))]):
        if t<TIMES[i0]:continue
        size=mix(96,75,appear)+11*merge
        widths=[]
        for j in range(i0,i1):
            f=1 if j==0 else fast(t,TIMES[j],.21)
            widths.append(len(REPLY[j])*size*f)
        xx=960-sum(widths)/2+size*.18*merge
        for j,w in enumerate(widths,i0):
            if w<=0:continue
            f=1 if j==0 else fast(t,TIMES[j],.21)
            new=t<TIMES[j]+.46 if j else t<42.84
            text(REPLY[j],xx+w/2,y+r*137+14*(1-f),size,C if new else W,510,f)
            xx+=w
def second(t):
    if t<40.92:sample(t)
    else:
        diagram(t)
        typed(t)
def frame(t):
    if t<25:return g.frame(t)
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    if t<25.56:pass
    elif t<29.54:
        with layer(1-e(29.27,29.54,t)):transform(t)
    if 29.36<=t<33.24:
        with layer(e(29.36,29.61,t)*(1-e(33.02,33.24,t))):attention(t)
    if 33.24<=t<37.21:
        with layer(1-e(36.86,37.21,t)):prediction(t)
    if 37.03<=t<54.38:
        with layer(1-e(54.02,54.38,t)):second(t)
    if t>=54.38:
        a=e(54.43,54.85,t)
        text('可我最初，连一个字都不会。',974,540+10*(1-a),63,W,490,a)
    return np.asarray(surface.makeImageSnapshot())
