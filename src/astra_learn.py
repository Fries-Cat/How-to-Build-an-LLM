"""Training sequence. Times are absolute positions on the supplied recording."""
import astra_inside as art
from astra_inside import (np,sk,g,BG,W,B,D,C,line,box,dot,glow,paint,color,poly,
    sin,cos,pi,tau,exp,clamp,e,u,tr,txt,text,beam,fast,lru_cache)
from astra_inside_v2 import pairs,batch,spline,glowline,flash
from pathlib import Path

SEED=713
PINK=0xffa5ca
PEARL=0xffdaeb
BLUE=0x74b6ff
ICE=0xdaedff
FAR=79.32
JOIN=87.
OUT=102.36
MUSIC=np.full((103*60,2),.45)
def levels(data):
    y=data.mean(axis=0).reshape(-1,735)
    p=abs(np.fft.rfft(y*np.hanning(735)))**2
    def band(lo,hi):
        x=np.sqrt(p[:,lo:hi].sum(1))
        x=np.convolve(x,np.hanning(7)/3,'same')
        for a,b in ((57,87),(87,103)):
            part=x[60*a:60*b]
            part[:]=np.clip(part/max(np.percentile(part,96),1e-12),0,1)
        return x
    MUSIC[:]=np.stack((band(0,4),band(7,72)),axis=1)
    envelope.cache_clear()
@lru_cache(None)
def envelope():return MUSIC
def attack(t,at,decay=7):
    return 0 if t<at else exp(-decay*(t-at))
@lru_cache(None)
def fixed(size):
    import os
    path=os.getenv("LLM_MONO","C:/Windows/Fonts/consola.ttf")
    f=sk.Font(sk.Typeface.MakeFromFile(path) or g.face(450),size)
    f.setSubpixel(True)
    f.setHinting(sk.FontHinting.kNone)
    return f
def mono(s,x,y,sz,col,a=1,mid=False):
    if a<=0:return
    f=fixed(sz)
    g.cv.drawString(s,x-f.measureText(s)/2 if mid else x,y+sz*.31,f,paint(col,a))

def rot(az,el):
    c,s=cos(az),sin(az)
    d,h=cos(el),sin(el)
    return np.array([[c, s*h,-s*d],[0,d,h],[s,-c*h,c*d]])
corners=np.array([[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1],
                  [-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]],float)
edges=np.array([(i+4*j,(i+1)%4+4*j) for i in range(4) for j in range(2)]+[(i,i+4) for i in range(4)])
LINES=sk.Canvas.kLines_PointMode
def lines(vertices,w,c,a):
    batch(pairs(vertices),w,c,a,LINES)
def squares(pts,w,c,a):
    if not len(pts) or a<.005:return
    p=paint(c,a,w)
    p.setStrokeCap(sk.Paint.kButt_Cap)
    g.cv.drawPoints(sk.Canvas.kPoints_PointMode,pairs(pts),p)
@lru_cache(None)
def noise():
    rng=np.random.default_rng(SEED)
    x=np.linspace(-.965,.965,16)
    q=np.stack(np.meshgrid(x,x,x),axis=-1).reshape(-1,3)
    return q,rng.normal(0,.13,q.shape),rng.uniform(0,tau,len(q)),rng.random(len(q)),rng.uniform(0,1,(1780,3))

def background(t,zoom,amp):
    q=noise()[-1]
    sky=(q[:,:2]-.5)*[2430,1500]
    sky*=1+.12*np.sin(q[:,2:]*4+.052*t)-.15*zoom
    sky[:,0]+=35*np.sin(4*q[:,2]+t*.11)
    sky+=[960,540]
    for i in range(3):batch(pairs(sky[i::3]),1.1+.5*i,ICE,(.14+.08*i)*(.75+.25*zoom))
    glow(965,454,1010,0x173871,.29+.10*amp)
    glow(960,395+zoom*110,550,0x50325d,(.12+.07*amp)*e(60,76,t))

def model(t,x,y,size,low,amp,wide):
    learn=e(57,76,t)
    az=.58+.18*(t-57)+.22*sin(t*.41)
    mat=rot(az,.43+.105*sin(t*.38)+.63*e(FAR,81.45,t))
    q,jitter,phase,tag,_=noise()
    init=1-e(57,57.68,t)
    if t>=JOIN:
        beat=attack(t,JOIN+3.84*int((t-JOIN)/3.84))
    else:beat=0
    size*=1+.028*low+.035*beat
    cen=np.array([x,y])
    def project(p):
        r=p@mat
        return r[:,:2]*size/(1+r[:,2:]*.085)+cen
    v=project(corners)
    rad=size*(2.6+.26*amp)
    glow(x,y,rad,B,.28+.21*beat)
    glow(x,y,size*1.85,0x1c448d,.37+.18*amp)
    for idx in ([0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]):
        poly(pairs(v[idx]),0x123269,.10)
    lines(v[edges],1.35,BLUE,.6)
    # The drifting lattice settles while its individual weights keep changing.
    r=q+jitter*((1-learn)*(.61+.45*np.cos(phase[:,None]+t*4))+1.95*init)
    xy=project(r)
    if t<59:
        good=(xy[:,1]>163)&(xy[:,1]<714)
        xy[~good]=-50
    rx,ry,rz=q.T
    bands=np.cos(6*ry+3.4*np.sin(2.3*rx+t*.94)+2.2*rz-t*3.28)
    pulse=np.cos(phase+t*(6+tag*14))
    wave=(.5+.5*pulse)*(1-.84*learn)+learn*(.42+.42*bands)
    rosy=(tag<.06+.22*learn)&(wave>.53)
    for i in range(4):
        sel=(~rosy)&(wave>=i*.25)&(wave<(i+1)*.25)
        squares(xy[sel],max(1.1,size*(.011+.010*i)),[B,BLUE,C,ICE][i],(.23+.19*i)*(.86+.14*amp))
    squares(xy[rosy],max(1.55,size*.041),PINK,.80)
    squares(xy[rosy&(wave>.865)],max(1.7,size*.048),PEARL,.95)
    # Illuminate successive planes as samples move in and gradients move back.
    sweep=(t-57)/1.92
    if t>=JOIN:sweep=(t-JOIN)/.96
    s=1-abs(1-sweep%2)
    hit=np.abs(rx+1-2*s)<.073
    if learn>.05:
        squares(xy[hit],max(1.32,size*.022),W,.68*learn)
        if size>108:
            panel=corners[[0,3,7,4]].copy()
            panel[:,0]=2*s-1
            p=pairs(project(panel))
            poly(p,BLUE,.065*learn)
            spline(p+[p[0]],1.25,ICE,.52*learn)
    lines(v[edges],1.15,ICE,.68)
    for j,(a,b) in enumerate(v):
        dot(a,b,2.4,W)
        if j%3==0:glow(a,b,18,B,.66)
    if beat>0:flash(x,y,beat,1.18)

# Prefix stays fixed across evaluation samples. All checkpoints are illustrative.
SAMPLES=[
 (57.,0,' %烬#む&7?',[.04,.13,.21,.28,.38,.48,.62]),
 (58.20,10,'的 是 是 花',[0,.24,.48,.72]),
 (60.12,50,'是桃子？',[0,.24,.48,.96]),
 (62.04,500,'是。粉头发。尖耳朵。',[0,.24,.48,.60,.72,.84,.96,1.08,1.20,1.32]),
 (63.96,2000,'是。女孩。祭司。',[0,.12,.36,.48,.60,.84,.96,1.08]),
 (65.88,10000,'总是笑，不喜欢掉眼泪。',[0,.12,.24,.48,.72,.84,.96,1.08,1.2,1.32,1.56]),
 (67.80,50000,'很温柔，爱美，也喜欢写诗。',[0,.12,.24,.48,.72,.84,.96,1.20,1.44,1.68,1.80,1.92,2.04]),
 (71.64,100000,'的每句话后面，都藏着一条小尾巴♪',[0,.24,.48,.72,.96,1.2,1.44,1.68,1.92,2.16,2.4,2.64,2.88,3.12,3.36,3.6]),
 (75.48,33550336,'，是桃子，是爱♪',[0,.24,.48,.72,1.2,1.68,1.92,2.4])]
def writing(t):
    fade=1-e(FAR,FAR+.35,t)
    if fade<=0:return
    k=max(i for i,a in enumerate(SAMPLES) if t+.00001>=a[0])
    start,step,s,beats=SAMPLES[k]
    dt=t-start
    sz=72 if k<7 else 64 if k==7 else 86
    fo=g.font(sz,505)
    ww=fo.measureText('昔涟'+s)
    x=960-ww*.5+(sz*.18 if s[-1] in '。？' else 0)
    y=798
    if k==8:
        glow(960,786,490,0x9c416d,.16*fade)
    x+=txt('昔涟',x,y,sz,PINK,505,a=fade)
    idx=0
    for ch in s:
        if ch==' ':
            x+=fo.measureText(ch)
            continue
        age=dt-beats[idx]
        idx+=1
        if age<-.0001:break
        w=fo.measureText(ch)
        onset=exp(-13*max(0,age))
        col=PINK if ch=='♪' or k==8 and ch=='爱' else W
        if onset>.05:glow(x+w*.5,y,64,B if col==W else PINK,onset*.32*fade)
        txt(ch,x,y-3*onset,sz,col,505,a=fade)
        x+=w
    text('随机初始化' if k==0 else '预训练',960,67,46,W,540,fade)
    text('从随机参数开始' if k==0 else '给出相同的开头，观察模型的续写',960,127,30,D,440,fade)
    s=f'{step:,}'
    w=fixed(37).measureText(s)
    xx=960-(w+254)/2
    txt('训练步数',xx,924,31,D,445,a=fade)
    mono(s,xx+147,926,37,PEARL if k==8 else ICE,fade)
    txt('（示意）',xx+w+154,924,26,D,430,a=fade)

def frame(t):
    t=round(t*60)/60
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    low,amp=envelope()[round(t*60)]
    z=e(FAR,81.84,t)
    x=960
    y=436+z*39
    size=149*(1-.55*z)
    background(t,z,amp)
    if t>=FAR:
        from astra_sky import network
        network(t,x,y,low,amp)
    model(t,x,y,size,low,amp,z)
    if t<FAR+.35:writing(t)
    return np.asarray(surface.makeImageSnapshot())

# Training sources are examples. Each cube supplies text to the same model.
DATA=[
 ('Wikipedia',-475,-287,65,-1),('GitHub',485,-280,70,1),
 ('图书',-686,-40,62,1),('学术论文',695,-50,59,-1),
 ('Amazon Reviews',-485,201,56,1),('Common Crawl',475,193,61,-1)]
@lru_cache(None)
def voxels():
    return np.stack(np.meshgrid(*[np.linspace(-.93,.93,7)]*3),axis=-1).reshape(-1,3)
def data_cube(i,x,y,r,t,opacity):
    if opacity<.01:return
    mat=rot(.64+.16*sin(.52*t+i),.97+.06*sin(.27*t+i))
    v=corners@mat
    v=v[:,:2]*r+[x,y]
    glow(x,y,r*2.6,B,.24*opacity)
    for ids,c,a in (([0,1,2,3],0x4981cb,.95),([0,1,5,4],0x1a3967,.98),([1,2,6,5],0x0e2142,.98)):
        poly(pairs(v[ids]),c,a*opacity)
    grid=voxels()
    spr=(grid@mat)[:,:2]*r+[x,y]
    batch(pairs(spr),2.3,ICE,.6*opacity)
    lines(v[edges],1.4,ICE,.86*opacity)
    for p in v:dot(*p,2,ICE,opacity)
    a=opacity*(1-e(87,88.3,t)*.10)
    if a>0:
        label=DATA[i][0]
        yy=y+r*1.62+26
        f=32 if t<87 else 32-3*e(87,88.3,t)
        # Local darkening under the label keeps passing particles out of its glyphs.
        with tr(x,yy):
            g.cv.scale(1,.30)
            glow(0,0,204,BG,.96*a)
        text(label,x,yy,f,ICE,510,a)

def streams(t,roots,cx,cy,low,amp):
    # Parallel light strands share a cubic path, ending on the model surface.
    d=roots-[cx,cy]
    unit=d/np.linalg.norm(d,axis=1,keepdims=True)
    a=.58+.18*(t-57)+.22*sin(t*.41)
    cube=corners@rot(a,1.06+.105*sin(t*.38))
    hull=cube[:,:2]*67.05*(1+.028*low)/(1+cube[:,2:]*.085)
    edge=hull[edges[:,1]]-hull[edges[:,0]]
    normal=edge[:,::-1]*[1,-1]
    normal/=np.maximum(.001,np.linalg.norm(normal,axis=1,keepdims=True))
    normal=np.vstack((normal,-normal))
    limit=(hull@normal.T).max(axis=0)
    dist=np.min(limit/np.maximum(.001,unit@normal.T),axis=1)
    ends=[cx,cy]+unit*dist[:,None]
    p0=roots
    q0=roots-.34*d
    q0[:,1]+=np.array([-44,-42,-146,-120,66,66])
    q1=ends+.27*d
    q1[:,1]+=np.array([72,72,84,84,-93,-93])
    v=np.linspace(0,1,45)[None,:,None]
    f=np.array([u(82.2+.48*i,JOIN,t) for i in range(6)])[:,None,None]
    g0=v*(f*f*(2-f))
    def at(z):
        a=1-z
        return a**3*p0[:,None,:]+3*a**2*z*q0[:,None,:]+3*a*z**2*q1[:,None,:]+z**3*ends[:,None,:]
    core=at(g0)
    flow=t>=JOIN
    for i,curve in enumerate(core):
        if f[i,0,0]<=0:continue
        pts=pairs(curve)
        spline(pts,6.5,B,.22)
        spline(pts,1.9,ICE,.84)
        if not flow:beam(*curve[-1],5+2*amp)
    # Offset strands taper at both ends.
    lanes=np.array([-42,-23,-11,11,23,42])[None,:,None,None]
    perp=unit[:,::-1]*[1,-1]
    branch=core[:,None,:,:]+np.sin(pi*g0[:,None,:,:])*lanes*perp[:,None,None,:]
    seg=branch[:,:,::4]
    lines(np.stack((seg[:,:,1:],seg[:,:,:-1]),axis=3),1,BLUE,.34)
    if not flow:return
    elapsed=t-JOIN
    beat=elapsed/.24
    # A new train of packets every string attack. Only the model updates on the bass.
    offset=np.arange(6)[:,None]*.5
    steps=beat+np.arange(4)[None,:]-offset
    phase=(steps%4)/4
    valid=beat-offset>=(-np.arange(4)[None,:])%4
    where=at(phase[:,:,None])
    for i in range(6):
        for j in range(4):
            if not valid[i,j]:continue
            q=phase[i,j]
            k=int(q*44)
            trail=pairs(core[i,max(0,k-4):k+1])+[tuple(where[i,j])]
            glowline(trail,2.2+.88*amp,.85)
            beam(*where[i,j],3.4+2.3*amp)
    # Many smaller samples travel simultaneously down the outer lanes.
    steps=np.arange(24)[None,:]
    p=((beat+steps*.43+offset)%6)/6
    pos=at(p[:,:,None])+np.sin(p*pi)[:,:,None]*perp[:,None,:]*np.tile(lanes.ravel(),4)[None,:,None]
    batch(pairs(pos),3.2,ICE,.78*e(0,.32,elapsed))
