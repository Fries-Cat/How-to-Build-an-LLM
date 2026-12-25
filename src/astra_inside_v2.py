"""Revised sampling and generation shot. Absolute music times, 60 fps."""
import astra_inside as first
from astra_inside import (np,g,sk,txt,dot,glow,line,box,paint,color,tr,layer,clamp,fast,e,u,mix,
                          BG,W,C,D,B,REPLY,text,poly,beam,pi,tau,sin,cos,exp)
from functools import lru_cache

def sec(t):
    return round(t*60)/60
RANK=sec(37.08)
LOCK=sec(39.)
START=sec(40.92)
WIDE=sec(48.6)
END=sec(54.36)
BEAT=.48
TICKS=[sec(40.92+i*BEAT) for i in range(29)]
# Original seconds: first attack, second release, third attack, third release.
# The following kick is a different voice and never triggers a return.
CUES=(
    (40.92,41.40,41.64,41.76), (42.00,42.36,42.60,42.72),
    (42.96,43.32,43.56,43.68), (43.80,44.28,44.52,44.64),
    (44.88,45.24,45.48,45.60), (45.72,46.20,46.44,46.56),
    (46.80,47.16,47.40,47.52), (47.64,48.12,48.36,48.48))
TRIPLES=[tuple(map(sec,row)) for row in CUES]
ON=[LOCK]+[row[-1] for row in TRIPLES]+TICKS[16:28:2]
assert len(ON)==len(REPLY) and ON==sorted(ON)
ICE=0xc7e0ff
INK=0x070e1b
def spline(points,width,c,a):
    if a<.003 or width<=0:return
    p=sk.Path()
    p.addPoly(points,False)
    g.cv.drawPath(p,paint(c,a,width))
def shade(x,y,X,Y,col,opacity):
    p=sk.Paint()
    p.setShader(sk.GradientShader.MakeLinear([(x,y),(X,Y)],[color(col,0),color(col,opacity)]))
    g.cv.drawRect(sk.Rect.MakeXYWH(0,0,1920,1080),p)
def glowline(pts,w,a):
    spline(pts,w*7,B,a*.09)
    spline(pts,w*2.5,B,a*.32)
    spline(pts,w,ICE,a)
def flash(x,y,power,r=1):
    if power<.004:return
    glow(x,y,260*r,B,.44*power)
    glow(x,y,84*r,C,.72*power)
    glow(x,y,31*r,W,power)
    dot(x,y,7*r,W,power)
    with tr(x,y,r):
        g.cv.scale(1,.024)
        glow(0,0,476,ICE,.76*power)
def candidate(t):
    # The scan is over BEFORE the sound returns at 39.000.
    selected=t>=LOCK
    dt=t-LOCK
    push=e(39.23,39.78,t)
    fade=1-e(39.24,39.69,t)
    grab=exp(-max(0,dt)*9) if selected else 0
    if fade>0:
        text('按概率采样',960,170,56,W,535,fade)
        text('示例概率',960,246,30,D,430,fade)
        target=[4,2,3,1,4,2,3,1][min(7,int(max(0,(t-RANK)/.24)))]
        for j,(name,p) in enumerate(zip(['那就','我','好','要','其他'],[42,26,16,8,8])):
            y=365+115*j
            fill=fast(t,RANK+.019*j,.28)
            v=1 if selected and j==0 else .16 if selected else 1
            a=fade*v
            if not selected and j==target:
                box(300,y-47,1320,94,5,0x263d64,.58)
                beam(320,y,7)
            if selected and j==0:
                box(0,y-48,1920,96,0,ICE,(.9+.1*grab)*fade)
                box(558,y-10,815,20,3,0x35578c,fade)
                for xx in (221,1699):dot(xx,y,6,INK,fade)
            else:
                box(558,y-10,815,20,3,0x1f2837,a)
                box(558,y-10,815*(.65+.35*fill)*p/42,20,3,0x86a7db,a)
                text(name,428,y,48,W,500,a)
            txt(str(p)+'%',1440,y,44,INK if j==0 and selected else W,500,a=a)
    if not selected:return
    if push>0:
        glow(960,540,870,0x264eb5,.25*push)
        p=fast(t,39.40,.72)
        w=225+360*p
        for j in (-1,1):
            x0=960+j*(w+400)
            x1=960+j*(191-38*p)
            glowline([(x0,539),(x1,539)],1.1,.9*push)
            for i in range(11):
                h=(i-5)*9
                spline([(x0,539+2*h),(x1+64*j,539+h),(x1,539+h*.3)],1,C,.21*push)
            beam(x1,539,4,p)
        if t>=39.96:
            for j in (-1,1):
                for k in range(32):
                    q=(k/32+1.2*(t-39.96))%1
                    x=960+j*(173+q*855)
                    h=21+165*q*q
                    line([(x,540-h),(x,540+h)],C,1.35,(1-q)*(.14+.55*e(40.4,40.91,t)))
    sz=48+push*71
    c=INK if push<.215 else W
    x=mix(428,960,push)
    y=mix(365,537,push)
    text('那就',x,y,sz,c,590)
    if selected and dt<.3:flash(1368,366,grab,1.07)
    if t>=39.96:
        flash(1113,539,.68*exp(-7*(t-39.96)),.74)
        flash(807,539,.68*exp(-7*(t-39.96)),.74)

def pos(t):
    j=max(k for k,stamp in enumerate(TICKS) if t>=stamp)
    f=clamp((t-TICKS[j])/.48)
    return j,f,exp(-f*5.4)
def batch(pts,w,c,a,mode=sk.Canvas.kPoints_PointMode):
    if a<.009 or len(pts)==0:return
    g.cv.drawPoints(mode,pts,paint(c,a,w))
def pairs(pts):
    return list(zip(pts[...,0].ravel().tolist(),pts[...,1].ravel().tolist()))
def project(points,az,el,dist,F=1650):
    """World is y up; transform through an orbit camera."""
    x,y,z=points[...,0],points[...,1],points[...,2]
    x1=x*cos(az)+z*sin(az)
    z1=z*cos(az)-x*sin(az)
    z2=z1*cos(el)-y*sin(el)
    y2=y*cos(el)+z1*sin(el)
    k=F/np.maximum(60,dist+z2)
    return np.stack([960+x1*k,417-y2*k],axis=-1)
@lru_cache(None)
def planes():
    # A sequence of transparent Transformer layers, arranged along x.
    zz=np.linspace(-1,1,17)
    yy=np.linspace(-1,1,23)
    yz=np.stack(np.meshgrid(yy,zz),axis=-1).reshape(-1,2)
    uv=np.vstack((np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]]),yz,
       np.array([(.0,v) for v in [-.8,-.4,0,.4,.8]])))
    xs=np.linspace(-1060,1060,41)
    a=np.empty((len(xs),len(uv),3))
    a[:,:,0]=xs[:,None]
    a[:,:,1:]=uv*[328,248]
    return a
@lru_cache(None)
def routes():
    rng=np.random.default_rng(145)
    # Feed-forward paths plus curved return paths surrounding the same stack.
    v=np.linspace(0,1,93)
    out=[]
    for j in range(122):
        r=rng.random()**.7
        ang=rng.uniform(0,tau)
        x=np.linspace(-1080,1080,len(v))
        y=255*r*cos(ang)*(.45+.55*np.sin(v*pi)**2)+28*np.sin(11*v+ang)
        z=190*r*sin(ang)*(.4+.6*np.sin(v*pi)**2)
        out.append(np.stack([x,y,z],axis=-1))
    for j in range(61):
        f=rng.random()
        th=(j%3-1)*1.8+.25*f
        h=(477+170*f)*np.sin(pi*v)
        out.append(np.stack([1080*np.cos(v*pi),h*cos(th),h*sin(th)],axis=-1))
    return np.asarray(out)
def passage(t):
    start,right,third,left=next(row for row in reversed(TRIPLES) if t>=row[0])
    if t<right:
        p=(t-start)/(right-start)
        # A single continuous sweep with no keyframe at the second attack.
        return p*(.8+.2*p*(3-2*p)),0.,exp(-16*(t-start)),'go'
    if t<third:return 1.,0.,exp(-19*(t-right)),'right'
    if t<left:return 1.,(t-third)/(left-third),exp(-17*(t-third)),'return'
    return 0.,1.,exp(-20*(t-left)),'left'

def camera(t):
    # Drift independently of kick transients, keeping both endpoints on screen.
    h=u(START,WIDE,t)
    return .38-.66*e(0,1,h),-.13+.24*e(0,1,h),2700+130*h

def feedback(p0,p3,back,mode):
    x,y=p0
    X,Y=p3
    route=(p0,(x+40,790-.29*(y-300)),(X-40,790-.29*(Y-300)),p3)
    first.arc(route,1,C,2,.55)
    for p in (p0,p3):
        dot(*p,8,ICE)
        dot(*p,5,INK)
    if mode!='return':return
    # Equal arc length per frame, including the tight turns at each edge.
    grid=np.linspace(0,1,81)
    curve=np.array([first.cubic(*route,q) for q in grid])
    length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
    v=np.interp(np.linspace(max(0,back-.29),back,25)*length[-1],length,grid)
    trail=[first.cubic(*route,q) for q in v]
    for i in range(6):
        glowline(trail[i*4:i*4+5],2+i*1.35,.15+i*.16)
    return trail[-1]

def lattice(t):
    front,back,strength,mode=passage(t)
    az,el,distance=camera(t)
    pg=project(planes(),az,el,distance)
    paths=project(routes(),az,el,distance)
    pg[:,:,1]-=82
    paths[:,:,1]-=82
    left,right=tuple(pg[0,-3]),tuple(pg[-1,-3])
    spot=first.span(left,right,front)
    active=np.interp(spot[0],pg[:,-3,0],np.arange(41))
    power=.74+.26*e(42.7,45.7,t)
    glow(930,359,1180,0x1f4d9a,.23+.07*strength)
    for i,route in enumerate(paths):
        if i<122:spline(pairs(route[::6]),.93,B,.20)
        elif i%3==1:spline(pairs(route[::2]),1.1,C,.12 if i%7 else .35)
    # Draw the distant layers first. These planes stay in three-space as the camera moves.
    order=range(41) if az>0 else reversed(range(41))
    for i in order:
        a=power*exp(-((i-active)/2.5)**2) if mode!='return' else 0.
        pulse=a*(.55+.45*strength)
        accent=i%5==0
        shape=pairs(pg[i,:5])
        if accent or a>.08:
            poly(shape,0x18325d,.09+a*.095)
        spline(shape,1.85 if accent else 1.0,ICE if accent else C,.24+.36*accent+.45*a)
        pts=pg[i,5:-5].reshape(17,23,2)
        if accent or a>.21:
            for row in pts[::4]:
                line([tuple(row[0]),tuple(row[-1])],C,1,.19+a*.18)
            for row in pts.swapaxes(0,1)[::5]:
                line([tuple(row[0]),tuple(row[-1])],C,1,.19+a*.18)
        batch(pairs(pts),1.65+1.5*a+.8*pulse,ICE if accent else C,.22+.22*accent+.5*a)
        if accent:
            for xy in shape[:4]:dot(*xy,2.8,W,.95)
    line([left,right],ICE,1.4,.46)
    ret=feedback(right,left,back,mode)
    if mode=='return':
        spot=ret
    elif mode=='go':
        for i in range(6):
            a=first.span(left,right,max(0.,front-(6-i)*.026))
            b=first.span(left,right,max(0.,front-(5-i)*.026))
            glowline([a,b],2+i*1.1,.12+.165*i)
    moving=mode in ('go','return')
    flash(*spot,(.79 if moving else .52)+.21*strength,power*(1.12+.26*strength))
    beam(*spot,(14 if moving else 11)+4*strength)
    dot(*spot,8+2*strength,W)
    shade(0,682,0,821,BG,.99)
    text('接上新 token，再预测下一个',960,963,36,D,450)


@lru_cache(None)
def globe():
    rng=np.random.default_rng(1082)
    # Point field on a sphere, with sparse long-range routes between actual surface points.
    theta=np.linspace(-1.92,1.92,218)
    phi=np.linspace(-.1,2.18,119)
    co=np.stack(np.meshgrid(theta,phi),axis=-1).reshape(-1,2)
    th,ph=co.T
    pts=np.stack([np.sin(th)*np.cos(ph),np.cos(th)*np.cos(ph),np.sin(ph)],axis=-1)
    heights=(.27+.19*np.sin(23*th+7*ph)+.16*np.cos(43*th-6*ph)+.18*np.cos(68*ph+6*th)+rng.random(len(th))*.42)
    peaks=heights*(rng.random(len(th))**2)
    indices=rng.integers(0,len(pts),size=(600,2))
    q=pts[indices]
    a=q[:,0];b=q[:,1]
    d=np.linalg.norm(a-b,axis=1)
    keep=(d<1.26)&(d>.28)
    a,b,d=a[keep],b[keep],d[keep]
    v=np.linspace(0,1,45)[None,:,None]
    r=a[:,None,:]*(1-v)+b[:,None,:]*v
    r/=np.linalg.norm(r,axis=-1,keepdims=True)
    r*=1+np.sin(v*pi)*d[:,None,None]*rng.uniform(.04,.31,(len(a),1,1))
    return pts,peaks,r,rng.random(len(a)),rng.random((950,3))
def horizon(t):
    j,f,hit=pos(t)
    dt=t-48.6
    a=e(48.6,49.65,t)
    scale=1.56-.42*fast(dt,0,1.25)-.35*u(0,5.76,dt)+hit*.015
    # The camera climbs above a field of active nodes. Layer activations become the skyline.
    radius=1440*scale
    y0=506+158*a+30*sin(dt*.65)
    cx=960+320*cos(.56*dt)
    ang=.21*dt-.65
    pitch=.26+.088*dt
    def world(q):
        x,y,z=q[...,0],q[...,1],q[...,2]
        xx=cos(ang)*x+sin(ang)*y
        yy=-sin(ang)*x+cos(ang)*y
        zz=cos(pitch)*z-sin(pitch)*yy
        yy=sin(pitch)*z+cos(pitch)*yy
        h=1.0/(1.0-.30*zz)
        return np.stack([cx+radius*xx*h,y0+radius*(1-yy*h)],axis=-1),zz
    pts,peaks,curves,offset,stars=globe()
    sky=stars[:,:2]*[1920,1080]
    sky[:,0]=(sky[:,0]+36*dt*stars[:,2])%1920
    batch(pairs(sky),1.35,C,.45)
    glow(cx,y0,1220,0x244f9d,.52)
    glow(cx,y0,510,0x3d72d9,.26+hit*.17)
    # A rim projected at the sphere's tangent.
    rr=radius/np.sqrt(1-.3**2)
    for i in range(6):
        dot(cx,y0+radius,rr+2+i*2.4,B,.11/(i+1),20+i*20)
    dot(cx,y0+radius,rr,0x07111e)
    dot(cx,y0+radius,rr,C,.9,2.2)
    proj,z=world(pts)
    net,depth=world(curves)
    near=np.max(depth,axis=1)>.31
    for i in np.flatnonzero(near):
        q=net[i];inside=(depth[i]>.26)|(((q[:,0]-cx)**2+(q[:,1]-y0-radius)**2)>rr**2)
        if inside.sum()<4 or np.min(q[:,1])>1080:continue
        if np.max(q[:,0])<0 or np.min(q[:,0])>1920:continue
        v=(offset[i]+dt*(.4+offset[i]*.37))%1
        k=int(v*44)
        ids=np.where(inside)[0]
        idx=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        for segment in idx:
            if len(segment)>=3:spline(pairs(q[segment]),.83+.62*offset[i],C,.13+.34*offset[i])
        if inside[k]:
            if i%6==0:beam(*q[k],3.5,.9)
            else:dot(*q[k],1.8,ICE,.95)
    signal=(np.sin(pts[:,0]*15+pts[:,2]*11-(j+f)*pi)+1)/2
    ripple=signal**8
    heights=peaks*(.052+.04*ripple+.019*hit)
    ends,_=world(pts*(1+heights[:,None]))
    visible=(z>.295)&(proj[:,1]<1190)&(proj[:,0]>-80)&(proj[:,0]<2000)
    bar=np.stack([proj,ends],axis=1)
    for k in range(4):
        sel=visible&(peaks*4>=k)&(peaks*4<k+1)
        batch(pairs(bar[sel]),1.25+.28*k,C,.17+.135*k,sk.Canvas.kLines_PointMode)
        batch(pairs(ends[sel]),1.8+k*.8,ICE,.35+.18*k)
    sel=visible&(ripple>.34)
    batch(pairs(ends[sel]),3.5,C,.89)
    for i in np.flatnonzero(visible&(peaks>.73)&(ripple>.23))[::2]:
        beam(*ends[i],4.45)
    flash(cx-120,y0-(rr-radius),.6+.35*hit,1.62)
    shade(0,530,0,216,BG,.82)

def words(t):
    n=max(i for i,x in enumerate(ON) if x<=t)
    dt=t-ON[n]
    hit=exp(-dt*9.2)
    broad=t>=WIDE
    fold=e(45.75,46.44,t)
    top=201 if broad else 824-61*fold
    size=76 if broad else 92-20*fold
    for l,(begin,end) in enumerate(((0,6),(6,15))):
        if n<begin:continue
        s=''.join(REPLY[begin:min(end,n+1)])
        gap=size*(.19 if s[-1]=='。' else 0)
        x=960-len(s)*size/2+gap
        y=top+(118 if broad else 96)*l
        if begin<=n<end:
            old=''.join(REPLY[begin:n])
            # The glyph has full opacity on the exact onset frame.
            txt(old,x,y,size,W,500)
            token=REPLY[n]
            xx=x+(len(old)+len(token)*.5)*size
            glow(xx,y,100,B,.31*hit)
            text(token,xx,y,size*(1+.078*hit),C if dt<.33 else W,560)
        else:text(s,960+gap,y,size,W,500)
def frame(t):
    if t<RANK:return first.frame(t)
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    if t<START:candidate(t)
    elif t<END:
        if t<WIDE:lattice(t)
        else:horizon(t)
        words(t)
    else:
        text('可我最初，连一个字都不会。',975,539,62,W,490,fast(t,54.36,.22))
    return np.asarray(surface.makeImageSnapshot())
