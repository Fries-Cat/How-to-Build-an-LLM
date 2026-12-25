"""Orthographic night Earth with a rotating network of elevated great-circle arcs.
Night lights texture: NASA Earth Observatory, Black Marble 2016, 0.1 degree.
https://science.nasa.gov/earth/earth-observatory/earth-at-night/maps/
"""
from astra_finale import *
from math import radians
R=686
LAT=radians(26)
@lru_cache(None)
def maps():
    from pathlib import Path
    source=Path("assets/BlackMarble_2016_01deg.jpg")
    if source.exists():
        tex=cv2.imdecode(np.fromfile(source,dtype=np.uint8),cv2.IMREAD_COLOR)
        if tex is None or tex.shape!=(1800,3600,3):
            raise ValueError("Expected a 3600 x 1800 Black Marble texture.")
    else:
        # Latitude / longitude grid for a fully offline build.
        tex=np.full((1800,3600,3),(22,11,5),dtype=np.uint8)
        tex[::100,:]=(64,40,20)
        tex[:,::100]=(64,40,20)
    tex=cv2.LUT(tex,np.clip((np.arange(256)/255)**.87*291-5,0,255).astype('uint8'))
    blur=cv2.GaussianBlur(cv2.resize(tex,(900,450)),(9,9),1.9)
    tex=cv2.addWeighted(tex,1,cv2.resize(blur,(3600,1800)),.34,-4)
    yy,xx=np.mgrid[-R:R,-R:R].astype(np.float32)/R
    z=np.sqrt(np.maximum(0,1-xx**2-yy**2))
    lat=-yy*cos(LAT)+z*sin(LAT)
    z0=z*cos(LAT)+yy*sin(LAT)
    lon=np.arctan2(xx,z0)
    my=np.clip(900-np.arcsin(np.clip(lat,-1,1))*1800/pi,0,1799).astype('float32')
    mx=(1800+lon*1800/pi).astype('float32')
    rim=(1-z)**4
    add=np.clip(rim[:,:,None]*np.float32([225,129,46])*(.53+.56*(1-yy[:,:,None])),0,255).astype('uint8')
    return tex,mx,my,add

@lru_cache(None)
def paths():
    # Real city positions. The network traffic is a visual metaphor.
    cities=np.array([(121.47,31.23),(139.7,35.7),(116.4,39.9),(103.8,1.35),(114,22.3),(127,37.55),
        (77.2,28.6),(72.8,19.1),(55.3,25.2),(100.5,13.7),(106.85,-6.2),(151,-33.9),
        (37.6,55.8),(28.9,41),(31.2,30),(-.13,51.5),(2.35,48.85),(13.4,52.5),(12.5,41.9),
        (18.4,-33.9),(36.8,-1.3),(3.4,6.5),(-43,-22.9),(-46.6,-23.5),(-74,40.7),(-71,42.3),
        (-99,19.4),(-118,34),(-122.4,37.8),(-123,49),(174.7,-36.8),(120.98,14.6),(121.5,25),
        (90.4,23.8),(67,24.8),(51.4,35.7),(46.7,24.7),(44.4,33.3),(49.9,40),(30.5,50.4),
        (18,59.3),(24.9,60.1),(-3.7,40.4),(-9.1,38.7),(10,36.8),(-7.6,33.6),(32.6,15.5),
        (28,-26.2),(-17.4,14.7),(-77,-12),(-58.4,-34.6),(-79.4,43.7),(144.96,-37.8),
        (104.1,30.65),(87.6,43.8),(106.7,10.8),(76.9,43.2),(135.5,34.7),(141.3,43.1)])
    # A symbolic US hub, not a real facility or a claim about network routing.
    cities=np.vstack(([-99,36],cities))
    lon,lat=np.radians(cities).T
    p=np.column_stack([np.cos(lat)*np.sin(lon),np.sin(lat),np.cos(lat)*np.cos(lon)])
    rng=np.random.default_rng(44)
    edges=[(0,i) for i in range(1,len(p))]
    a,b=p[np.array(edges)].transpose(1,0,2)
    v=np.linspace(0,1,70)[None,:,None]
    curve=a[:,None,:]*(1-v)+b[:,None,:]*v
    curve/=np.linalg.norm(curve,axis=2,keepdims=True)
    height=np.linalg.norm(a-b,axis=1)*rng.uniform(.10,.246,len(a))
    curve*=1+height[:,None,None]*np.sin(pi*v)
    dist=np.linalg.norm(a-b,axis=1)
    order=np.argsort(dist+rng.uniform(-.32,.32,len(a)))
    start=np.empty(len(a))
    start[order]=np.arange(len(a))*.125
    travel=.56+.96*dist
    return p,curve,start,travel,rng.random((2300,3))

def globe(t):
    h=e(133.08,135.96,t)
    far=e(135,141.72,t)
    r=385+1340*(1-h)+360*(1-far)+14*sin(.45*t)
    cx=960-8*(1-h)
    cy=(423+r*sin(radians(10)))*(1-h)+(593-63*far-47*e(145,150.36,t))*h
    lam=-99+53*e(135,141,t)+110*e(139,153.8,t)
    lo=radians(lam)
    p,curves,start,travel,stars=paths()
    pts=stars[:,:2]*[2120,1080]-[100+44*sin(t*.42),0]
    g.cv.clear(color(0x02050d))
    for i in range(3):batch(pairs(pts[i::3]),1.1+i*.75,ICE,.42+.11*i)
    glow(cx,cy,r*1.76,0x193f88,.45)
    for i in range(14):
        dot(cx,cy,r+2,0x3e94ff,.137/(i+1)**.65,10+i*i*.9)
    tex,mx,my,add=maps()
    view=cv2.remap(tex,mx+np.float32(lam*10),my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    img=sk.Image.fromarray(cv2.cvtColor(cv2.add(view,add),cv2.COLOR_BGR2BGRA),colorType=sk.ColorType.kBGRA_8888_ColorType)
    g.cv.save()
    g.cv.clipPath(sk.Path().addCircle(cx,cy,r),True)
    g.cv.drawImageRect(img,sk.Rect.MakeXYWH(cx-r,cy-r,r*2,r*2),sk.SamplingOptions(sk.FilterMode.kLinear))
    g.cv.restore()
    dot(cx,cy,r,0xbce5ff,.93,2.6)
    sun=.93*(1-e(136,140,t))
    x=.0+.30*sin((t-134)*.53)
    glow(cx+r*x,cy-r*sqrt1(x),430,BLUE,.45*sun)
    flash(cx+r*x,cy-r*sqrt1(x),sun,2.3)
    # Earth-fixed coordinates to camera; occlude arcs on the far side.
    m=np.array([[cos(lo),sin(LAT)*sin(lo),cos(LAT)*sin(lo)],
                [0,-cos(LAT),sin(LAT)],[-sin(lo),sin(LAT)*cos(lo),cos(LAT)*cos(lo)]])
    pt=p@m
    xx,yy=pt[0,:2]*r+[cx,cy]
    def origin():
        if pt[0,2]<.01:return
        a=e(133.18,133.6,t)*(1-e(136.2,137.25,t))
        if a:
            with tr(xx+226,yy-131):
                g.cv.scale(1,.35)
                glow(0,0,409,0x00030b,a)
                glow(0,0,346,0x00030b,a)
            line([(xx,yy),(xx+85,yy-85),(xx+364,yy-85)],GOLD,2.3,a)
            txt('OpenAI 数据中心',xx+93,yy-133,36,HONEY,545,a=a)
        glow(xx,yy,192,EMBER,.82)
        for j in range(2):
            q=((t-133.08)/.96+j*.5)%1
            dot(xx,yy,14+66*q,GOLD,(1-q)**1.5,2.4)
        spark(xx,yy,11+4*wave(t-135))
        flash(xx,yy,exp(-4*(t-133.08))+.72*attack(t,135),1.7)
    if t<135:
        origin()
        return
    world=curves@m
    proj=world[:,:,:2]*r+[cx,cy]
    z=world[:,:,2]
    seen=(z>=0)|((world[:,:,:2]**2).sum(2)>1.001)
    age=t-135-start
    for j in np.flatnonzero(age>=0):
        alpha=1-.46*e(3,7,age[j])
        cut=int(min(69,age[j]*69/travel[j]))
        sel=np.flatnonzero(seen[j,:cut+1])
        if not len(sel):continue
        part=proj[j]
        if np.min(part[:,0])>1920 or np.max(part[:,0])<0:continue
        for idx in np.split(sel,np.flatnonzero(np.diff(sel)>1)+1):
            if len(idx)<2:continue
            path=pairs(part[idx])
            spline(path,3.9,BLUE,.23*alpha)
            spline(path,1.33,GOLD if j%4==0 else ICE,.81*alpha)
        f=(age[j]/travel[j])%1
        k=int(f*69)
        if seen[j,k] and seen[j,k+1]:
            x,y=art.span(part[k],part[k+1],f*69-k)
            if j%4==0:spark(x,y,4,alpha)
            else:beam(x,y,4,alpha)
    origin()
    for i,(x,y,z0) in enumerate(pt):
        if not i or z0<.01 or age[i-1]<travel[i-1]:continue
        xx=cx+x*r;yy=cy+y*r
        spark(xx,yy,5+wave(t-135)*2+5*attack(age[i-1],travel[i-1]))
    a=e(144.6,145.56,t)*(1-e(149.6,150.36,t))
    if a>0:
        shade(0,817,0,1055,0x030612,a*.98)
        text('于是，我开始听见整个世界。',976,965,56,W,470,a)
def sqrt1(x):return max(0,1-x*x)**.5
