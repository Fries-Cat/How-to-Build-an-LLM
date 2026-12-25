"""Perspective PCB and rack aisle."""
from astra_finale import *
sample=sk.SamplingOptions(sk.FilterMode.kLinear)
def warp(img,quad,alpha=1):
    if alpha<.005:return
    m=sk.Matrix()
    if m.setPolyToPoly([(0,0),(img.width(),0),(img.width(),img.height()),(0,img.height())],quad):
        g.cv.save()
        g.cv.concat(m)
        g.cv.drawImage(img,0,0,sample,paint(W,alpha))
        g.cv.restore()

@lru_cache(None)
def board():
    old=g.cv
    s=sk.Surface(2048,1420)
    g.cv=s.getCanvas()
    g.cv.clear(color(0x04101a))
    rng=np.random.default_rng(422)
    with tr(1024,710):
        for side in [-1,1]:
            with tr():
                g.cv.scale(side,1)
                for i in range(96):
                    y=(i-48)*8
                    x=422+int(rng.integers(8,240))
                    end=y*1.5
                    line([(330,y),(x,y),(x+abs(y*.5),end),(1050,end)],0x32668c,2.6,.69)
                    dot(x+abs(y*.5),end,3.4,GOLD,.66)
                for i in range(46):
                    x=(i-23)*17
                    line([(x,371),(x,470),(1.47*x,665),(1.47*x,714)],0x4993bd,3,.51)
                    line([(x,-371),(x,-470),(1.47*x,-665),(1.47*x,-714)],0x4993bd,3,.51)
                for i in range(210):
                    x=rng.integers(495,998);y=rng.integers(-650,650)
                    if i%3:
                        box(x,y,22,9,1,0x03070d)
                        box(x,y,4,9,1,0xacb8b5);box(x+18,y,4,9,1,0xacb8b5)
                    else:dot(x,y,5,GOLD,.75,1.6)
                for i in range(9):
                    x=740;y=-528+i*119
                    for j in range(12):
                        box(x-10,y+7*j,168,3,1,0x97acb8)
                    box(x,y-6,148,95,7,0x0b1828)
                    box(x+3,y-3,142,89,6,0x334960,1,2)
                    for k in range(7):line([(x+24,y+15+k*8),(x+120,y+15+k*8)],0x526d82,1.35,.6)
        for r,c in [(479,0x132c3b),(472,0x768da0),(466,0x13232e),(444,0x314454),(439,0x081722),(393,0x345878),(383,0x0b1728)]:
            box(-r,-r,2*r,2*r,20,c)
        for i in range(86):
            for j in (-1,1):
                box(-422+i*9.9,j*408,5,10,1,GOLD,.8)
                box(j*410,-422+i*9.9,10,5,1,GOLD,.8)
        for i in (-1,1):
            for j in (-1,1):
                dot(452*i,452*j,14,0x91aabc);dot(452*i,452*j,9,0x193049)
                line([(452*i-7,452*j),(452*i+7,452*j)],BLUE,3)
            for j in range(4):
                box(304*i-48,-302+j*158,96,138,5,0x3e5674)
                for l in range(14):
                    box(304*i-44,-296+j*158+l*9,88,7,0,0x061529)
        box(-238,-316,476,632,8,0xbbd7e3)
        box(-232,-310,464,620,6,0x092041)
        for i in range(12):
            for j in range(16):
                x=-224+i*37.5;y=-302+j*37.8
                box(x,y,34,35,2,0x296491 if (i//3+j//4)%2 else 0x214770)
                for h in range(6):
                    box(x+2,y+2+h*5,29,3,0,0x6cbbd9,rng.uniform(.2,.9))
        glow(0,0,590,BLUE,.22)
        box(-142,-66,284,132,6,0x091a30)
        box(-142,-66,284,132,6,BLUE,1,2)
        mono('GPU',0,0,92,ICE,1,True)
    g.cv=old
    return s.makeImageSnapshot()

def silicon(t):
    dt=t-117.72
    a=e(0,3.84,dt)
    b=e(3.56,7.68,dt)
    d=1070+1770*a+4700*b
    m=rot(-.37+.60*a-.34*b,.64+.57*a-.34*b)
    def view(x,z,h=0):
        X,Y,Z=np.array([x,h,z])@m
        return 960+X*1130/(d+Z),448+Y*1130/(d+Z)
    def face(x,z,h=0):
        return [view(x+sx*982,z+sz*681,h) for sx,sz in [(-1,1),(1,1),(1,-1),(-1,-1)]]
    shift=e(3.7,7.1,dt)
    for j in (1,0):
        for i in (-1,0,1,2):
            x=(i-shift*.5)*2048;z=(j-shift*.5)*1420
            opacity=1 if i==j==0 else e(1.76,3.45,dt)
            if not opacity:continue
            poly(face(x,z,95),0x122032,opacity)
            warp(board(),face(x,z),opacity)
            spline(face(x,z)+face(x,z)[:1],2,ICE,.43*opacity)
            for k in range(8):
                q=(dt/.96+k*.125)%1
                dx=(1 if k%2 else -1)*(252+q*692)
                dy=(k-3.5)*121
                end=view(x+dx,z+dy,-5)
                line([view(x+dx*.87,z+dy,-5),end],GOLD,2.2,.87*opacity)
                spark(*end,max(2,6-4*b),opacity)
    if dt>3.84:
        for j in range(2):
            row=(j-shift*.5)*1420
            for i in range(3):
                x=(i-1-shift*.5)*2048
                for h in [-65,65]:
                    xx=x+2048*((dt/.96+i*.2+j*.5)%1)
                    if h<0:xx=x+2048-(xx-x)
                    line([view(x,row+h,-180),view(x+2048,row+h,-180)],GOLD,1.5,.58)
                    spark(*view(xx,row+h,-180),5.4)
    glow(960,437,481,BLUE,.17+.13*wave(dt))
    shade(0,564,0,901,BG,.995)
    if t<121.56:caption('GPU','模型中的大量矩阵运算，可以在 GPU 上并行完成')
    else:caption('多卡协作','多块 GPU 通过高速互连，共同承担计算任务')

@lru_cache(None)
def rack(which):
    old=g.cv
    s=sk.Surface(464,1536)
    g.cv=s.getCanvas()
    g.cv.clear(color(0x080e17))
    rng=np.random.default_rng(744+which)
    for x in [0,437]:
        box(x,0,26,1536,3,0x1b293d)
        box(x,0,3,1536,1,0x43566a)
        for j in range(44):box(x+8,20+34*j,9,19,3,0x070b11)
    for j in range(20):
        y=67+j*71
        box(28,y,408,68,2,0x152234)
        box(31,y+3,402,63,2,0x090d16)
        for k in range(7):
            x=40+k*47
            box(x,y+6,44,55,3,0x19293b)
            for n in range(7):line([(x+5,y+12+n*7),(x+38,y+12+n*7)],0x03070c,3.4)
            box(x+6,y+49,17,4,0,0x46556d)
            if rng.random()>.43:dot(x+35,y+52,2.6,GOLD if rng.random()<.25 else MINTLED)
        box(378,y+7,45,54,3,0x132840)
        for n in range(3):dot(388+n*12,y+16,3,ICE if n==0 else MINTLED)
        box(387,y+29,29,23,3,0x030915)
        if j%4==1:
            glow(387,y+15,63,BLUE,.44)
            for k in range(4):
                route=((390+k*6,y+42),(429,y+102),(320,y+114),(391+k*6,y+183))
                art.arc(route,1,BLUE if k==0 else 0x365d96,3.4,1)
    mono('RACK  /  0'+str(which+1),47,34,24,C)
    line([(30,1501),(433,1501)],BLUE,4,.85)
    g.cv=old
    return s.makeImageSnapshot()
MINTLED=0x51efd6

def aisle(t):
    dt=t-125.4
    advance=dt*1.54+dt**2*.50+dt**3*.073
    vp=467+45*sin(dt*.62)
    focus=955+44*sin(dt*.81)
    def p(x,y,z):
        return (focus+x*905/z,vp+y*905/z)
    glow(focus,vp,704,0x2d80c7,.6)
    for side in [-1,1]:
        poly([(focus,vp),(-900 if side<0 else 2820,-1440),(-900 if side<0 else 2820,2420)],0x07121f,.94)
        for top in [-1,1]:
            for x in (.2,.68,1,1.1,1.5):
                a=p(x*side,top*1.68,.78)
                line([(focus,vp),a],BLUE,1.4,.54)
            for x in (1.42,1.38):
                line([(focus,vp),p(x*side,top*1.67,.9)],BLUE,11,.19)
                line([(focus,vp),p(x*side,top*1.67,.9)],ICE,2.35,.9)
    n0=int(advance/1.05)
    for n in reversed(range(n0,n0+32)):
        z=n*1.05-advance+1.12
        Z=z+1.05
        if Z<1.15:continue
        lit=e(0,.19,dt-(n%5)*.12)
        for side in (-1,1):
            def a(y,dep):return p(1.58*side,y,dep)
            quad=[a(-1.68,z),a(-1.68,Z),a(1.68,Z),a(1.68,z)]
            if side>0:quad=[quad[i] for i in [1,0,3,2]]
            warp(rack(n%4),quad,.78+.22*lit)
            if z<9:warp(rack(n%4),[quad[3],quad[2],a(5.04,Z if side<0 else z),a(5.04,z if side<0 else Z)],.17)
            line([a(-1.68,z),a(1.68,z)],BLUE,1.5,.63)
            if n%2==0:
                line([a(-1.61,z),a(1.61,z)],BLUE,5,.22)
            if z<13:
                for j in range(5):
                    hit=.5+.5*sin(n*7+j*4+dt*15)
                    k=a(-1.34+j*.64,z+.22)
                    glow(*k,56/z,BLUE,.48*hit)
                    dot(*k,max(1,6/z),GOLD if j%3==0 else ICE,lit)
        line([p(-1.55,1.68,z),p(1.55,1.68,z)],BLUE,1.2,.35)
        if n%2==0:
            line([p(-1.54,-1.69,z),p(1.54,-1.69,z)],0x2d435b,17/z)
            line([p(-.65,-1.68,z),p(.65,-1.68,z)],ICE,16/z,.98)
            line([p(-.65,1.68,z),p(.65,1.68,z)],BLUE,25/z,.12)
    glow(focus,vp,476,0x5a9ced,.39+.19*wave(dt))
    glow(focus,vp,168,ICE,.29)
    a=1-e(129.24,130.44,t)
    shade(0,650,0,986,BG,.96*a)
    caption('OpenAI 数据中心','服务器组成集群，运行 GPT，响应来自各地的请求',a)
    # Lights converge at the same screen position as the geographic origin.
    if t>130.44:
        for i in range(22):
            pos=(t-130.44-i*.071)/.90
            if not 0<pos<1:continue
            x0=1.58*(-1 if i%2 else 1)
            y0=1.26*sin(i*2.37)
            def packet(q):
                return (focus+x0*605*(1-q)**1.35,vp+y0*605*(1-q)**1.35)
            line([packet(max(0,pos-.19)),packet(pos)],GOLD,3,.83)
            spark(*packet(pos),8-3*pos)
        spark(focus,vp,6+13*e(131.55,133.08,t))
    flash(focus,vp,e(131.78,133.08,t),1+e(131.78,133.08,t)*2)
def hardware(t):
    if t<125.4:silicon(t)
    else:aisle(t)
