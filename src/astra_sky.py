"""Dolly up over a three-dimensional landscape of text sources."""
from astra_learn import *
from astra_inside_v2 import shade

@lru_cache(None)
def atlas():
    # Render small data blocks in several brightnesses for the distant landscape.
    prev=g.cv
    surface=sk.Surface(96*5,96)
    g.cv=surface.getCanvas()
    g.cv.clear(0)
    for i in range(5):
        px,py=i*96+48,48
        p=(corners@rot(.58,1.025))[:,:2]*25+[px,py]
        if i>=3:glow(px,py,47,B,.35)
        for ids,c,a in (([0,1,2,3],0x3770b4,.95),([0,1,5,4],0x193461,1),([1,2,6,5],0x12254a,1)):
            poly(pairs(p[ids]),0x070f1f,1)
            poly(pairs(p[ids]),c,a*(.15+.18*i))
        lines(p[edges],2.9,BLUE,.25+.15*i)
        lines(p[[0,1,1,2,2,3,3,0]],1.45,ICE,.28+.15*i)
        if i>2:
            for v in (.22,.45,.68):
                line([art.span(p[0],p[3],v),art.span(p[1],p[2],v)],ICE,1.5,.54)
    g.cv=prev
    return surface.makeImageSnapshot(),[sk.Rect.MakeXYWH(96*i,0,96,96) for i in range(5)]

@lru_cache(None)
def city():
    rng=np.random.default_rng(819)
    # Districts with alleys, each containing independent text samples.
    gx,gz=np.meshgrid(np.arange(-66,67),np.arange(-66,67))
    ix,iz=gx.ravel(),gz.ravel()
    x=ix*101+(ix//6)*42
    z=iz*101+(iz//6)*42
    d=np.hypot(x,z)
    mask=(d>510)&(d<6800)&(rng.random(len(x))>.085)
    x=x[mask];z=z[mask];d=d[mask]
    n=len(x)
    hills=(np.sin(x/365)*np.cos(z/331)+np.cos(x/684-z/269))*.5
    size=11+21*rng.random(n)**1.7+6*hills
    y=322-196*hills-93*rng.random(n)
    c=np.column_stack([x,y,z])
    c[:,[0,2]]+=rng.normal(0,5,(n,2))
    bright=rng.choice(5,n,p=[.20,.34,.29,.135,.035])
    # Smaller points at different heights preserve parallax during the lift.
    dust=rng.uniform([-6500,40,-6500],[6500,550,6500],(38000,3))
    dust=dust[np.linalg.norm(dust[:,[0,2]],axis=1)>490]
    return c,size,bright,dust,rng.uniform(0,1,n)

def survey(t,cx,cy,amp):
    stamp=t-FAR
    lift=e(FAR,81.72,t)
    yaw=.59+.31*lift+.013*(t-81.72)
    pitch=.46+.63*lift+.034*sin(stamp*.45)
    distance=1260+4280*lift+500*e(81.72,87,t)+135*sin((t-87)*.38)
    m=rot(yaw,pitch)
    # Stage distances are in world units. The high camera faces down at the ground.
    def project(p):
        q=p@m
        k=1480/np.maximum(50,distance+q[:,2])
        return q[:,:2]*k[:,None]+[cx,cy],k
    c,size,bright,dust,tag=city()
    xy,k=project(c)
    r=size*k
    a=e(FAR+.15,FAR+.80,t)
    if a<.001:return
    dxy=xy-[cx,cy]
    r2=np.sum(dxy*dxy,axis=1)
    visible=(xy[:,0]>-90)&(xy[:,0]<2010)&(xy[:,1]>-90)&(xy[:,1]<1170)&(r2>(172-25*lift)**2)&(k<2.45)
    stars,ks=project(dust)
    keep=(stars[:,0]>0)&(stars[:,0]<1920)&(stars[:,1]>0)&(stars[:,1]<1080)&(ks<1.25)
    batch(pairs(stars[keep]),1.8,C,.52*a)
    order=np.flatnonzero(visible)
    order=order[np.argsort(k[order])]
    img,rects=atlas()
    coords=xy[order]-r[order,None]*1.92
    xforms=[sk.RSXform.Make(s,0,x,y) for (x,y),s in zip(coords.tolist(),(r[order]/25).tolist())]
    tex=[rects[i] for i in bright[order]]
    g.cv.drawAtlas(img,xforms,tex,[],sk.BlendMode.kModulate,
        sk.SamplingOptions(sk.FilterMode.kLinear),None,paint(W,a*(.87-.34*e(81.72,87,t))))
    # Bright data packets cross the city toward the central training run.
    if t<81.24:return
    active=(tag<.037)&(np.linalg.norm(c[:,[0,2]],axis=1)<4690)&(np.linalg.norm(c[:,[0,2]],axis=1)>1300)
    v=dxy[active]
    root=xy[active]
    phase=tag[active,None]/.041
    ends=[cx,cy]+v*85/np.linalg.norm(v,axis=1,keepdims=True)
    delta=v[:,::-1]*[1,-1]*(phase-.5)
    def along(p):
        return root*(1-p)+p*ends+delta*p*(1-p)
    f=np.clip((t-81.24-phase*3.5)/(JOIN-81.24-phase*3.5),0,1)
    seg=np.array([along(f*i/12) for i in range(13)])
    lines(np.stack((seg[1:],seg[:-1]),axis=2),1.12,BLUE,.30*a)
    if t<JOIN:
        batch(pairs(along(f)[f[:,0]>0]),3.15,ICE,.78)
    else:
        q=((t-JOIN)/1.92+phase*5)%1
        lines(np.stack((along(np.maximum(0,q-.04)),along(q)),axis=1),1.6,ICE,.56)
        batch(pairs(along(q)),2.8+amp*1.2,W,.94)

def network(t,cx,cy,low,amp):
    survey(t,cx,cy,amp)
    h=e(FAR,81.72,t)
    scale=4.4/(1+3.4*h)
    drift=(t-83.16)*.023
    roots=[]
    for i,(_,x,y,r,z) in enumerate(DATA):
        dx=sin(drift)*z*93
        dy=sin(.29*(t-83.16)+i*.74)*21
        roots.append((cx+(x+dx)*scale,cy+(y+dy)*scale))
    roots=np.array(roots)
    glow(cx,cy,360,0x050e20,.94*h)
    if t>=82.2:streams(t,roots,cx,cy,low,amp)
    for i,((label,_,_,r,z),(x,y)) in enumerate(zip(DATA,roots)):
        if not (-220<x<2140 and -180<y<1250):continue
        opacity=e(79.5+.18*i,80.91+.16*i,t)
        glow(x,y,207*scale,0x01081a,.95*opacity)
        data_cube(i,x,y,r*.83*scale*(1+.025*low),t,opacity)
    if t>=81:
        glow(cx,cy-163,142,BG,.78*e(81,81.66,t))
        with tr(cx,cy-163):
            g.cv.scale(1,.38)
            glow(0,0,202,BG,.98*e(81,81.66,t))
        text('大语言模型',cx,cy-163,31,W,500,e(81,81.66,t))
    shade(0,782,0,1010,BG,.98*e(80,81,t))
    if t<JOIN:
        a=e(80.42,81.12,t)
        text('训练数据示例',960,923,48,W,510,a)
        text('从书籍、网页和代码中提取文本',960,996,32,ICE,450,a)
    else:
        i=min(3,int((t-JOIN+1e-6)/3.84))
        heading,cap=[
            ('预测','根据前文，预测下一个 token 的概率分布'),
            ('计算损失','原文中下一个 token 的预测概率越低，损失越大'),
            ('反向传播','计算损失对各个参数的梯度'),
            ('更新参数','优化器根据梯度调整参数，继续下一轮训练')][i]
        text(heading,960,921,51,W,530)
        text(cap,960,997,34,ICE,450)
