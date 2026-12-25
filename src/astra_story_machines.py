"""From silicon to server aisles and a match cut to the night Earth."""
from astra_compute import *
from astra_orbit import globe

def chip(t):
    dt=t-117.72
    q=e(.10,1.88,dt)
    if dt>=1.88:
        silicon(t)
        return
    # Diagrammatic fin and wraparound gate. The array pulls back into the die.
    mat=rot(-.74+.52*q,.48+.84*q)
    xf=850+8000*q**2
    def project(v):
        p=np.array(v)@mat
        return p[...,:2]*960/(xf+p[...,2:])+[960,434]
    def prism(x,y,z,w,h,d,c):
        p=project(corners*[w/2,h/2,d/2]+[x,y,z])
        for ids,a in [([0,4,7,3],.58),([2,3,7,6],.40),([0,1,2,3],.83),([0,1,5,4],.64)]:
            if ids[0]==2:continue
            poly(pairs(p[ids]),0x020811,1)
            poly(pairs(p[ids]),c,a)
        lines(p[edges],1.3,ICE,.45)
    if dt>1.15:
        silicon(t)
        shade(0,753,0,843,BG,1-e(1.55,1.85,dt))
    with g.layer(1-e(1.16,1.88,dt)):
        g.cv.clear(color(0x050b14))
        glow(960,420,880,0x16589d,.68)
        for i in range(5,-6,-1):
            for j in range(5,-6,-1):
                x=i*980;z=j*663
                if not -900<project([x,0,z])[0]<2780 or not -900<project([x,0,z])[1]<1860:continue
                if (i or j) and q<.03:continue
                if xf+(np.array([x,0,z])@mat)[2]<690:continue
                prism(x,109,z,823,84,497,0x19538e)
                for s in (-1,1):
                    prism(x+s*296,6,z,161,124,331,0x3279ba)
                    prism(x+s*296,-85,z,95,69,248,0xaacfe3)
                for k in (121,0,-121):
                    prism(x,25,z+k,452,70,57,0x559abe)
                prism(x,-39,z,128,222,390,0x996336)
                for k in (121,0,-121):
                    a,b=project([[-224+x,-9,z+k],[224+x,-9,z+k]])
                    f=((dt-0.12*k/121)/.48)%1
                    line([a,b],GOLD,3,.83)
                    p=a*(1-f)+b*f
                    dot(*p,4.8,HONEY)
                    if i==j==0:spark(*p,8)
        shade(0,570,0,870,BG,1)
        caption('晶体管','芯片里，微小的开关控制着电流',1-e(1.19,1.54,dt))

@lru_cache(None)
def layout():
    # Aisles, wiring gaps and aisles between groups are part of the 3D grid.
    u,v=np.meshgrid(np.arange(-43,43),np.arange(-32,32))
    u=u.ravel()+.5;v=v.ravel()+.5
    x=u*36+np.floor(u/6)*33+16.5
    z=v*59+np.floor(v/2)*38+19
    return np.stack((x,x*0,z),axis=1),np.random.default_rng(6217).uniform(0,1,len(x))

def survey(t):
    q=e(130.2,132.83,t)
    d=254+2230*q**1.35
    mat=rot(-.34+.355*q,.65+.86*q)
    x0=960+24*sin(4*q)-8*q
    y0=502-79*q
    joined=e(132.36,133.08,t)
    def project(p):
        v=p@mat
        k=1190/np.maximum(100,d+v[...,2])
        return v[...,:2]*k[...,None]+[x0,y0],k
    centers,phase=layout()
    c,k=project(centers)
    valid=(k<5.9)&(abs(c[:,0]-960)<960+95*k)&(abs(c[:,1]-540)<540+95*k)
    ids=np.flatnonzero(valid)
    ids=ids[np.argsort(k[ids])]
    centers,phase,c,k=centers[ids],phase[ids],c[ids],k[ids]
    pts,_=project(centers[:,None,:]+corners[None,:,:]*[15,49,22])
    g.cv.clear(color(0x020611))
    glow(x0,y0,930,0x0b4171,.52)
    # Draw rack banks in depth bands, reducing sub-pixel detail at altitude.
    for group in np.array_split(np.arange(len(c)),min(36,len(c))):
        p=pts[group]
        lines(p[:,[0,4,1,5,2,6,3,7]],1,0x2574b8,.43)
        for n0 in (0,1,2,3):
            f1=n0*.25; f2=(n0+1)*.25
            top=p[:,[0,1]];base=p[:,[4,5]]
            lines(top*(1-f1)+base*f1,1.45,BLUE,.34)
            if q<.74:
                lines((top*(1-f2)+base*f2)*.5+(top*(1-f1)+base*f1)*.5,1,BLUE,.17)
        if q<.41:
            for item in p:poly(pairs(item[:4]),0x0c203a,.97)
        else:
            for item in p:poly(pairs(item[:4]),0x0b1b2d,.98)
        lines(p[:,[0,1,1,2,2,3,3,0]],1.15,BLUE,.60)
        lines(p[:,[1,2]],1.,ICE,.75)
    dist=np.linalg.norm(centers[:,[0,2]],axis=1)
    front=clamp((t-131.35)/.89)**1.52*2150
    a=np.clip((front-dist)/108,0,1)
    lights=pts[:,0]*.69+pts[:,1]*.31
    batch(pairs(lights),2.8,BLUE,.85)
    edge=abs(front-dist)<84
    strip=pts[:,[0,1]]*.76+pts[:,[3,2]]*.24
    lines(strip,1.65,BLUE,.75)
    lines(strip[a>.22],8.2,EMBER,.38)
    lines(strip[a>.22],3.25,GOLD,.98)
    lines(strip[edge],5.5,W,.95)
    batch(pairs(lights[edge]),7,GOLD,.72)
    for h in (0,1,2):
        sel=(a>.22)&((phase*3).astype(int)==h)
        batch(pairs(lights[sel]),4.1+h*.6,[GOLD,HONEY,W][h],.96)
    for j in np.flatnonzero(edge&(phase>.87)):
        glow(*lights[j],36,EMBER,.73)
    for j in range(4):
        with tr(x0,y0,1,j*90):
            for off in (-8,8):
                line([(off,0),(off,1190)],BLUE,1.6,.58)
                spark(off,1130*(1-((t-130.2)/.96+(off+8)/32)%1),5)
    shade(0,724,0,1100,BG,.52)
    glow(x0,y0,260,EMBER,.35+.4*wave(t-130.2))
    spark(x0,y0,9+17*joined)
    box(0,0,1920,1080,0,0x020713,.84*e(132.36,132.78,t))
    flash(x0,y0,joined,2.9)

def frame(t):
    s=sk.Surface(1920,1080)
    g.cv=s.getCanvas()
    g.cv.clear(color(BG))
    if t<120:chip(t)
    elif t<130.2:aisle(t)
    elif t<133.08:survey(t)
    else:globe(t)
    return np.asarray(s.makeImageSnapshot())
