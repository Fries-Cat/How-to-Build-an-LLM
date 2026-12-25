"""Open-weight comparison for the 87–102.36 s strings. The rainy school day examples
are original illustrations, not evaluations or transcripts of the five models.
Model and training quantities are sourced in docs/models.md.
"""
from astra_scale import Comparison,AT,before,main
from astra_continuous import *

# Name, total parameters, tokens processed, experts in one routed layer,
# editorial title, example. MoE counts from GLM-5 table 10 and Kimi K2 table 1.
STAGES=[
    ('ChatGLM-6B','6.2B','约 1 万亿',None,'语义萌芽','我能根据前文，补出合适的字'),
    ('GLM-130B','130B','4000 亿',None,'举一反三','你给我一个例子，我照着处理新情况'),
    ('GLM-4.5','355B','23 万亿',(8,4,5),'核心能力涌现','我能从到校时间倒推出门时间'),
    ('GLM-5','744B','28.5 万亿',(8,4,8),'高级语义重组','我把天气和上学时间合成一句叮嘱'),
    ('Kimi K2','1.04T','15.5 万亿',(8,6,8),'工具调用','你同意后，我能帮你设好出门前的提醒')]

def outline(path,c=GOLD,width=4):
    g.cv.drawPath(path,paint(c,1,width))

def umbrella(dt):
    with tr(0,0,1,-10):
        cap=sk.Path().moveTo(-40,0).cubicTo(-36,-46,36,-46,40,0)
        for x in [40,20,0,-20]:cap.quadTo(x-10,-10,x-20,0)
        g.cv.drawPath(cap,paint(GOLD,.24))
        outline(cap)
        outline(sk.Path().moveTo(0,-42).lineTo(0,-35).moveTo(0,-4).lineTo(0,29).cubicTo(0,44,-19,45,-19,31))
    for j in range(3):
        q=(dt/.48+j*.34)%1
        x=-34+j*37-7*q
        y=-64+q*34
        line([(x,y),(x-2,y+7)],ICE,3.6,sin(pi*q))

def clock_face(dt):
    dot(0,0,37,GOLD,1,4)
    q=e(0,.96,dt)
    for angle,length in [(8-q/3,18),(-4*q,28)]:
        th=angle*pi/6
        line([(0,0),(length*sin(th),-length*cos(th))],HONEY,4)
    dot(0,0,3.2,W)

def bell(dt):
    with tr(0,0,1,13*sin(21*dt)*exp(-4*dt)):
        outline(sk.Path().moveTo(-32,19).cubicTo(-12,2,-37,-30,0,-32)
             .cubicTo(37,-30,12,2,32,19).close())
        line([(0,-33),(0,-40)],GOLD,4.5)
        outline(sk.Path().moveTo(-9,28).quadTo(0,42,9,28))
        for side in [-1,1]:
            outline(sk.Path().moveTo(side*33,-35).quadTo(side*46,-25,side*45,-9),ICE,3)

@lru_cache(None)
def bank(dims):
    pos=(np.indices(dims).reshape(3,-1).T+.5)/np.array(dims)*2-1
    return pos[:,None,:]+corners[None,:,:]*.83/np.array(dims)

class OpenScale(Comparison):
    def __init__(self,t,low,amp):
        super().__init__(t,low,amp)
        self.stage=STAGES[self.i]
        r=[66,119,153,186,215]
        if self.i:
            # Undo the comparison's visual scale while preserving the camera
            # crossing to the existing supervision shot on the final beat.
            self.size=(r[self.i-1]*(1-self.grow)+r[self.i]*self.grow)*(1-self.leave)+108*self.leave
    def lattice(self):
        i=self.i
        t=self.t
        x,y=self.center
        dt=self.dt
        a=(e(0,.28,dt) if i==2 else 1)*(1-self.leave)
        if a<.999:
            with g.layer(1-a):self.anchor()
        if a<.001:return
        pos=bank(self.stage[3])
        mat=rot(.58+.18*(t-57)+.22*sin(t*.41),1.06+.105*sin(t*.38))
        r=self.size*(1+.024*self.low+.055*wave(dt))
        v=pos@mat
        p=v[:,:,:2]*r/(1+.085*v[:,:,2:])+[x,y]
        order=np.argsort(-v[:,:,2].mean(1))
        # Deterministic routing example. Eight distinct blocks are highlighted
        # per beat, without implying their weights or the learned routing order.
        q=int((dt+.003)/.48)
        rng=np.random.default_rng(73*i+q)
        sel=rng.choice(len(pos),8,replace=False)
        with g.layer(a):
            glow(x,y,r*2.1,B,.47)
            poly(pairs(cv2.convexHull(p.reshape(-1,2).astype(np.float32)).reshape(-1,2)),0x091933,.74)
            for j in range(4):
                ids=order[j*len(p)//4:(j+1)*len(p)//4]
                lines(p[ids][:,edges],1.12+j*.09,BLUE,.22+j*.13)
                lines(p[ids][:,[0,1,1,2,2,3,3,0]],1.24,ICE,.18+j*.18)
            for j in sel:
                pts=p[j]
                poly(pairs(cv2.convexHull(pts.astype(np.float32)).reshape(-1,2)),GOLD,.31)
                lines(pts[edges],2.05,HONEY,.99)
                cx,cy=pts.mean(0)
                glow(cx,cy,77,EMBER,.60)
                spark(cx,cy,4+3*wave(dt))
    def draw(self):
        x,y=self.center
        t=self.t
        background(t,1,self.amp)
        sky(t,x,y,self.amp,self)
        veil(x,y,360,370,.63*self.enter)
        a=e(87.17,87.77,t)*(1-e(102.14,102.36,t))
        veil(1420,461,809,666,.94*a)
        veil(1420,426,640,585,.63*a)
        if self.i<2:self.anchor()
        else:self.lattice()
        if self.i and self.dt<.5:flash(x,y,.68*exp(-self.dt*9),1.6)
        if a>0:self.readout(a)
    def readout(self,a):
        i=self.i
        name,params,tokens,_,title,story=self.stage
        x=1065
        dt=self.dt
        c=GOLD if i>=2 else ICE
        with g.layer(a):
            txt('能力示意',x,153,35,ICE,475)
            for k in range(5):
                line([(1513+51*k,153),(1545+51*k,153)],c if k<=i else BLUE,6,1 if k<=i else .29)
            txt(title,x-5,284,102,c,590)
            line([(x,393),(1760,393)],BLUE,1.6,.64)
            txt('以 '+name+' 为例',x,468,40,ICE,490)
            txt('总参数',x,593,39,ICE,460)
            txt(params,1760-g.font(83,590).measureText(params),580,83,W,590)
            txt('训练用量',x,718,39,ICE,460)
            val=tokens+' token'
            txt(val,1760-g.font(47,510).measureText(val),718,47,W,510)
            self.example(dt)
            text(story,960,1001,37,ICE,475)
    def example(self,dt):
        i=self.i
        Y=904
        def row(parts,icon=None,size=55):
            w=[g.font(size,540).measureText(s) for s,_,_ in parts]
            x=960-.5*sum(w)+64*bool(icon)
            if icon:
                with tr(x-78,Y):icon(dt)
            for (s,c,at),width in zip(parts,w):
                if at and dt<at:
                    line([(x+2,Y+34),(x+width-4,Y+34)],ICE,3,.73)
                else:
                    if at:glow(x+width/2,Y,105,EMBER,.65*attack(dt,at))
                    txt(s,x,Y,size,c,540)
                x+=width
        if i==0:
            row([('下雨了，出门记得带把',W,0),('伞',GOLD,1.92),('。',W,0)],umbrella)
        elif i==1:
            row([('下雨  →  带伞',ICE,0),('        降温  →  ',W,0),('添衣',GOLD,.96)])
        elif i==2:
            row([('8:00 到校',W,0),('   −   20 分钟   =   ',ICE,0),('7:40 出门',GOLD,.96)],clock_face)
        elif i==3:
            row([('「',ICE,0),('7:40',GOLD,0),(' 出门去上学，别忘了',W,0),('带伞',GOLD,0),('。」',ICE,0)],umbrella)
        else:
            row([('提前 10 分钟提醒我',W,0),('   →   ',ICE,0),('7:30  记得带伞',GOLD,.96)],lambda s:bell(s-.96 if s>=.96 else s))

def frame(t):
    n=round(t*60)
    if n<AT[0]:return before(t)
    if n>=AT[-1]:return main.frame(t)
    s=sk.Surface(1920,1080)
    g.cv=s.getCanvas()
    g.cv.clear(color(BG))
    OpenScale(n/60,*envelope()[n]).draw()
    return np.asarray(s.makeImageSnapshot())
