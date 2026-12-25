"""Audition for the string passage. Uses the original 60 fps music clock.
Brown et al. 2005.14165 Table 2.1, Fig. 3.10, Table 3.9 (few-shot 2D+).
Du et al. 2112.06905 Table 1, Table 4 and Appendix F (600B training run).
"""
from astra_continuous import *
import astra_continuous as main
from astra_training_v3 import frame as before

AT=[87*60]+FRAMES
SIZES=[66,90,119,177,211]
PARAMS=['2.7B','6.7B','13B','175B','1.2T']
ZH=['27 亿','67 亿','130 亿','1750 亿','1.2 万亿']
RATES=['不到两成','约三成','约一半','100%']
LIT=[.15,.33,.49,1.]

class Comparison(Campus):
    def __init__(self,t,low,amp):
        super().__init__(t,low,amp)
        i=self.i=max(j for j,n in enumerate(AT) if round(t*60)>=n)
        dt=self.dt=t-AT[i]/60
        self.enter=e(87,88.38,t)
        self.leave=e(101.86,AT[-1]/60,t)
        self.grow=1-(1-clamp(dt/.48))**3
        self.size=(SIZES[max(0,i-1)]*(1-self.grow)+SIZES[i]*self.grow)*(1-self.leave)+self.leave*self.size
        if i==0:self.size=61+5*self.enter
        a=1-self.leave
        self.center=(a*(960-440*self.enter+18*sin((t-87)*.7)*self.enter)+self.center[0]*self.leave,
                     a*(475-18*self.enter)+self.center[1]*self.leave)
    def project(self,p,t):
        m,d=survey_camera(t)
        q=e(87,102.36,t)
        yaw=.056*(102.36-90.84)+.15
        z=.5-.5*cos((t-87)*tau/5.76)
        mat=rot(yaw*q,0)@m@rot(.205*q,-.19*q-.19*sin(pi*q))
        v=p@mat
        dist=d-2490*q-375*z*sin(pi*q)
        k=1480/np.maximum(160,dist+v[:,2])
        return v[:,:2]*k[:,None],k
    def dim(self):
        box(0,0,1920,1080,0,BG,.34-.23*self.enter)
    def draw(self):
        t=self.t
        x,y=self.center
        background(t,1,self.amp)
        sky(t,x,y,self.amp,self)
        veil(x,y,360,370,.63*self.enter)
        a=e(87.18,87.88,t)*(1-e(102.14,102.36,t))
        veil(1420,461,789,660,.94*a)
        veil(1420,426,640,585,.58*a)
        if self.i==4:
            self.experts()
        else:self.anchor()
        if self.i and self.dt<.5:
            flash(x,y,.68*exp(-self.dt*9),1.6)
        if a>0:self.readout(a)
    def experts(self):
        # Show the expert bank as a 4 x 4 x 4 array. Two experts per layer
        # light up at a time. The shared weights are outside this schematic.
        t=self.t
        x,y=self.center
        k=e(0,.41,self.dt)*(1-self.leave)
        with g.layer(1-k):
            if k<1:self.anchor()
        if k<=.001:return
        r=self.size*(1+.024*self.low)
        mat=rot(.58+.18*(t-57)+.22*sin(t*.41),1.06+.105*sin(t*.38))
        pos=np.indices((4,4,4)).reshape(3,-1).T*.50-.75
        q=pos[:,None,:]*(1+.09*k)+corners[None,:,:]*.206
        v=q@mat
        p=v[:,:,:2]*r/(1+.085*v[:,:,2:])+[x,y]
        order=np.argsort(-v[:,:,2].mean(1))
        front=order[-28:]
        step=int((self.dt+.001)/.48)
        hot=front[[(step*7+1)%28,(step*9+16)%28]]
        with g.layer(k):
            glow(x,y,r*2.24,B,.45)
            for j in order:
                h=j in hot
                pts=p[j]
                for face in [[0,1,2,3],[0,1,5,4],[1,2,6,5]]:
                    poly(pairs(pts[face]),GOLD if h else 0x123365,.62 if h else .46)
                lines(pts[edges],2.8 if h else 1.65,HONEY if h else BLUE,.96 if h else .72)
                lines(pts[[0,1,1,2,2,3,3,0]],1.5,W,.74)
                for f in (.25,.5,.75):
                    line([pts[0]*(1-f)+pts[3]*f,pts[1]*(1-f)+pts[2]*f],HONEY if h else ICE,1.3,.56)
            for j in hot:
                cx,cy=p[j].mean(0)
                glow(cx,cy,132,EMBER,.81)
                spark(cx,cy,7+5*wave(self.dt))
    def readout(self,a):
        i=self.i
        gold=i>=3
        c=GOLD if gold else ICE
        x=1080
        with g.layer(a):
            txt('GPT-3' if i<4 else 'GLaM    /    混合专家模型',x,161,47,c,550)
            line([(x,218),(1752,218)],BLUE,1.6,.64)
            w=txt(PARAMS[i],x-7,331,151,W,610)
            txt(ZH[i]+' 个参数',x,467,41,ICE,470)
            txt('训练用量',x,579,36,ICE,470)
            txt(('3000' if i<4 else '6000')+' 亿 token',1352,579,48,W,535)
            if i<4:
                txt('加法正确率',x,695,36,ICE,470)
                txt(RATES[i],1416,687,62,c,590)
                line([(x,776),(1752,776)],C,8,.29)
                span=672*LIT[i]
                line([(x,776),(x+span,776)],c,8)
                if gold:spark(x+span,776,10+wave(self.dt)*7)
                else:beam(x+span,776,8)
            else:
                txt('每个 token 激活',x,695,36,ICE,470)
                txt('96.6B',1416,687,62,c,590)
                line([(x,776),(1752,776)],C,8,.29)
                line([(x,776),(x+54,776)],c,8)
                spark(x+54,776,10)
            title,desc=[
              ('参数越多，模型就越会算吗？','给几个例子，再让不同大小的 GPT-3 做两位数加法'),
              ('训练量相同，参数更多','四种规模的 GPT-3 都训练了 3000 亿个 token'),
              ('48 + 76 = ？','像这样的两位数加法，13B 模型能答对约一半'),
              ('48 + 76 = 124','在这组两位数加法测试中，175B 模型全部答对'),
              ('参数过万亿，怎样节省计算量？','GLaM 每处理一个 token，只激活约 8% 的参数')
            ][i]
            caption(title,desc)

def frame(t):
    n=round(t*60)
    if n<AT[0]:return before(t)
    if n>=AT[-1]:return main.frame(t)
    s=sk.Surface(1920,1080)
    g.cv=s.getCanvas()
    g.cv.clear(color(BG))
    Comparison(n/60,*envelope()[n]).draw()
    return np.asarray(s.makeImageSnapshot())
