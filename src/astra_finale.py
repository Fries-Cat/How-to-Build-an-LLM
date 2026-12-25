"""Closing sequence, 60 fps on the original music clock."""
from astra_training_v2 import *
from astra_string_shots import light
import cv2
cv2.setNumThreads(1)
GOLD=0xffcc80
HONEY=0xffe1a3
EMBER=0xf59349
NIGHT=0x060913
def wave(t,beat=.48):
    return exp(-((t+.007)%beat)*9)
def spark(x,y,r=6,a=1):
    glow(x,y,r*9,EMBER,.42*a)
    glow(x,y,r*3,GOLD,.82*a)
    dot(x,y,r,HONEY,a)
    dot(x,y,r*.54,W,a)

def stream(route,t,alpha=1,col=GOLD):
    art.arc(route,1,col,1.9,.64*alpha)
    if t<0:return
    q=t%1
    head=art.cubic(*route,q)
    pts=[art.cubic(*route,max(0,q-j*.015)) for j in range(9)]
    spline(pts,4,col,.76*alpha)
    if col==GOLD:spark(*head,6,alpha)
    else:beam(*head,5,alpha)

def cube(t,x,y,r,a=1):
    with g.layer(a):
        model(104+t*.67,x,y,r,.45*wave(t),.5,1)
        glow(x,y,r*1.8,EMBER,.20+.09*wave(t))
@lru_cache(None)
def field_image():
    old=g.cv
    s=sk.Surface(1920,1080)
    g.cv=s.getCanvas()
    g.cv.clear(color(BG))
    sky(87,960,475,.5)
    g.cv=old
    return s.makeImageSnapshot()
def underlay(t):
    # Re-enter the same field of sources from the closing pretraining shot.
    q=e(102.36,104.08,t)
    size=1.45-.35*q+.07*sin(.4*t)
    with tr(960,452,size),tr(-960,-475):
        g.cv.drawImage(field_image(),0,0,sk.SamplingOptions(sk.FilterMode.kLinear))
    box(0,0,1920,1080,0,BG,.53+.36*q)
    shade(0,635,0,901,BG,.97)
def title(label,sub):
    shade(0,720,0,891,BG,.98)
    caption(label,sub)
def sft(t):
    dt=t-102.36
    underlay(t)
    start=e(.02,1.27,dt)
    cx=960+457*start
    cy=445
    for j in range(9):
        side=1 if j%2 else -1
        x=1920 if side>0 else 0
        y=120+91*j
        route=((x,y),(520 if x==0 else 1500,y),(cx-120,cy+(j-4)*80),(cx,cy))
        stream(route,dt/.96+.1*j,1-start*.92,GOLD if j%3 else ICE)
    with tr(0,0):
        x=220
        for i,(key,val) in enumerate([('指令','把 Hello World 翻译成中文。'),('示范回答','你好，世界。')]):
            a=e(.3+.72*i,.72+.72*i,dt)
            y=307+i*257+30*(1-a)
            c=ICE if not i else GOLD
            if a>0:
                txt(key,x,y-93,35,c,500,a=a)
                line([(x+194,y-93),(x+730,y-93)],c,1,.47*a)
                txt(val,x,y,59 if not i else 70,W if not i else HONEY,540,a=a)
                route=((x+779,y),(1180,y),(1120,cy),(1333,cy))
                for k in range(4):
                    stream(route,(dt-i*.33)/1.44+k*.25,a,ICE if not i else GOLD)
    cube(dt,cx,cy,92+65*start)
    if dt<1:flash(cx,cy,.75*attack(dt,0,4),1.4)
    title('监督微调   SFT','用成对的指令和示范回答，教模型遵循指令')
def preference(t):
    dt=t-107.64
    underlay(t)
    chosen=e(1.36,1.63,dt)
    text('请用一句话解释彩虹。',960,142,59,W,520)
    text('人类偏好',960,251,32,D,470)
    for j,(label,answer) in enumerate([('A','阳光在水滴中折射、反射并分散成七彩光。'),('B','彩虹有许多颜色。')]):
        y=354+154*j
        c=GOLD if j==0 else ICE
        a=(1-.75*chosen*j)*e(.06+j*.24,.39+j*.24,dt)
        if not j:box(233,y-58,1454,116,26,0x473524,.87*chosen)
        dot(310,y,33,c,a,2)
        mono(label,310,y,38,c,a,True)
        txt(answer,384,y,49,W,480,a=a)
        if not j:
            line([(1568,y),(1584,y+15),(1614,y-18)],GOLD,6,chosen)
            glow(1590,y,120,EMBER,attack(dt,1.54)*.68)
    for j,x in enumerate((400,1520)):
        route=((x,591),(x,738),(715 if not j else 1205,711),(960,711))
        for i in range(4):
            stream(route,(dt-1.45)/.96-i*.25,chosen)
    cube(dt,960,705,66)
    title('直接偏好优化   DPO','用偏好比较直接调整模型，让它更倾向于人们选中的回答')
def feedback(t):
    dt=t-112.44
    underlay(t)
    h=.48+.52*e(0,1.03,dt)
    lhs=960-468*h
    rhs=960+468*h
    text('另一种偏好训练方法',960,119,41,ICE,500)
    route1=((lhs,356),(lhs+188,167),(rhs-188,167),(rhs,356))
    route2=((rhs,548),(rhs-188,741),(lhs+188,741),(lhs,548))
    if h>.05:
        for i in range(5):
            stream(route1,(dt-.33)/1.92-i*.2,h,ICE)
            stream(route2,(dt-1.38)/1.92-i*.2,h,GOLD)
        text('生成回答  →',960,300,42,ICE,530,h)
        text('←  评分反馈',960,605,42,GOLD,530,h)
        score=('.62','.75','.81','.91')[min(3,int(dt/.96))]
        mono('+0'+score,960,448,87,HONEY,e(1.38,1.8,dt),True)
    cube(dt,lhs,446,110)
    text('语言模型',lhs,704,42,W,500)
    if h>.02:
        with g.layer(h):
            for j in range(4):
                with tr(rhs,446,1,dt*22+j*24):
                    box(-94-j*4,-94-j*4,188+8*j,188+8*j,28,GOLD,.84-j*.14,2.8)
            light0=wave(dt)
            glow(rhs,446,155,EMBER,.64+.25*light0)
            for j in range(4):
                ht=35+21*j+12*sin(dt*6+j)
                box(rhs-61+34*j,494-ht,19,ht,5,GOLD,.97)
            text('奖励模型',rhs,704,42,GOLD,500)
    title('基于人类反馈的强化学习   RLHF','先用偏好数据训练奖励模型，再用评分引导语言模型学习')
def frame(t):
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    if t<107.64:sft(t)
    elif t<112.44:preference(t)
    elif t<117.72:feedback(t)
    elif t<133.08:
        from astra_compute import hardware
        hardware(t)
    elif t<150.36:
        from astra_orbit import globe
        globe(t)
    else:
        from astra_many import windows
        windows(t)
    return np.asarray(surface.makeImageSnapshot())
