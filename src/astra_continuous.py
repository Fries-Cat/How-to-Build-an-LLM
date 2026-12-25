"""A single camera follows the model through pretraining and alignment."""
from astra_training_v3 import Inflow,FRAMES
from astra_finale import *
import astra_string_shots as diagrams

def veil(x,y,w,h,a):
    if a<.005:return
    with tr(x,y):
        g.cv.scale(w,h)
        p=sk.Paint()
        p.setShader(sk.GradientShader.MakeRadial((0,0),1,
            [color(BG,a),color(BG,a*.95),color(BG,a*.55),color(BG,0)],[0,.50,.76,1]))
        g.cv.drawCircle(0,0,1,p)

class Campus(Inflow):
    def __init__(self,t,low,amp):
        super().__init__(t,low,amp)
        # Match the incoming dolly, then track around the same sources.
        self.slide=e(90.84,93.83,t)
        self.pull=e(90.84,94.35,t)
        self.swivel=e(94.2,102.36,t)
        self.post=e(102.36,107.64,t)
        self.finish=e(112.44,117.72,t)
        self.size=168-60*self.pull+26*self.post-23*self.finish
        self.center=(892-490*self.slide+36*self.swivel+54*self.finish,441+12*self.swivel-7*self.finish)
    def project(self,p,t):
        m,d=survey_camera(t)
        yaw=.056*(t-90.84)+.15*self.swivel
        pitch=-.29+.29*self.pull-.19*self.swivel+.31*self.post-.14*self.finish
        q=p@(rot(yaw,0)@m@rot(.205,pitch))
        dist=d-3540+1830*self.pull-730*self.swivel+1130*self.post-780*self.finish
        k=1480/np.maximum(160,dist+q[:,2])
        return q[:,:2]*k[:,None],k
    def dim(self):
        box(0,0,1920,1080,0,BG,.52-.41*e(90.84,92.35,self.t))
    def legend(self):pass
    def scene(self):
        t=self.t
        x,y=self.center
        background(t,1,self.amp)
        sky(t,x,y,self.amp,self)
        # Keep the packet flow legible at the edges of the projection.
        veil(1250,452,975,593,.84*e(90.84,91.56,t))
        veil(x,y,380,370,.69*e(90.84,91.56,t))
    def anchor(self):
        model(self.t,*self.center,self.size,self.low,self.amp,1)

def prediction(scene,s):
    x,y=scene.center
    # Data already entering the cube supplies the prefix. Only the candidates
    # branch out into the right-hand side of the field.
    a=e(.36,.83,s)
    cx=x-250*(1-scene.slide)-83
    veil(cx,y-310,327,137,.96*a)
    text('天空是',cx,y-303,62,W,520,a)
    text('前文',cx,y-365,30,ICE,460,a)
    for i,(token,p) in enumerate([('灰',55),('蓝',20),('其他',25)]):
        a=e(.46+i*.17,1.32+i*.17,s)
        if a<=0:continue
        Y=y+(i-1)*242
        for k in range(-8,9):
            h=k*p*.12
            route=((x+64,y+(i-1)*42+h*1.35),(x+504,y+(i-1)*39+h*1.3),
                   (1170,Y+h),(1444,Y+h*.15))
            art.arc(route,a,ICE if k==0 else BLUE,2.7 if k==0 else 1.3,.96 if k==0 else .51)
            if k%4==0:diagrams.flow(route,s,.68+.24*(i+k/4+2),1.2,False,e(.66,1,a))
        b=e(.74,1,a)
        if b:
            beam(1444,Y,6,b)
            text(token,1554,Y,64 if i<2 else 47,PINK if i==1 else W,525,b)
            mono(str(p)+'%',1660,Y,57,PINK if i==1 else ICE,b)
            line([(1503,Y+65),(1503+248*p/55,Y+65)],BLUE,5,b)
    text('候选概率示例',1601,808,30,ICE,440,e(1.68,1.99,s))

def training(scene,n):
    t=scene.t
    i=max(j for j,v in enumerate(FRAMES) if n>=v)
    q=(n-FRAMES[i])/(FRAMES[i+1]-FRAMES[i])
    if i==0:prediction(scene,.36+3.48*q)
    else:
        x,y=scene.center
        # Trace the selected output into the loss plot, then carry the reverse
        # signal and the parameter update back into the original model.
        tip=[(0,0),(809,633),(802,441),(850,534)][i]
        for j in range(-3,4):
            path=((x+70,y+16*j),(x+241,y+j*27),(tip[0]-79,tip[1]+j*9),tip)
            if i>1:path=path[::-1]
            art.arc(path,1,PINK,1.7,.52)
            diagrams.flow(path,t-90.84,j*.19,.96,True,.92)
        with tr(1241,447,.79),tr(-960,-440):
            if i==1:diagrams.loss(float(np.interp(q,[0,1/3,1],[0,1.44,3.84])),scene.low,scene.amp)
            if i==2:diagrams.gradients(float(np.interp(q,[0,2/3,1],[0,3.10,3.84])),scene.low,scene.amp)
            if i==3:diagrams.update(3.84*q,scene.low,scene.amp,True)
    scene.anchor()
    caption(*[('预测','根据前文，预测下一个 token 的概率分布'),
        ('计算损失','原文里是「蓝」。模型给它的概率越低，损失越大'),
        ('反向传播','从输出端往回，逐层计算损失对参数的梯度'),
        ('更新参数','这里用梯度下降法调整参数，让这个样本的损失降低')][i])

def supervised(scene):
    dt=scene.t-102.36
    cx,cy=scene.center
    for i,(key,val) in enumerate([('指令','把 Hello World 翻译成中文。'),('示范回答','你好，世界。')]):
        a=e(.00+.72*i,.32+.72*i,dt)
        x=959
        y=334+i*285
        c=ICE if not i else GOLD
        txt(key,x,y-93,35,c,500,a=a)
        line([(x+194,y-93),(x+730,y-93)],c,1.5,.65*a)
        txt(val,x,y,59 if not i else 70,W if not i else HONEY,540,a=a)
        route=((x-45,y),(717,y),(738,cy),(cx+76,cy))
        for k in range(4):
            stream(route,(dt-i*.72)/1.44-k*.25,a,c)
    scene.anchor()
    caption('监督微调   SFT','用成对的指令和示范回答，教模型遵循指令')

def choose(scene):
    dt=scene.t-107.64
    x,y=scene.center
    chosen=e(1.36,1.63,dt)
    text('请用一句话解释彩虹。',1260,199,53,W,520)
    text('人类偏好',1260,302,32,ICE,470)
    for j,(label,answer) in enumerate([('A','阳光在水滴中折射、反射，分散成彩色光。'),('B','彩虹有许多颜色。')]):
        Y=430+165*j
        c=GOLD if j==0 else ICE
        a=(1-.68*chosen*j)*e(.06+j*.24,.39+j*.24,dt)
        if not j:box(764,Y-58,1020,116,26,0x473524,.88*chosen)
        dot(824,Y,28,c,a,2)
        mono(label,824,Y,35,c,a,True)
        txt(answer,884,Y,38,W,480,a=a)
        if not j:
            line([(1696,Y),(1712,Y+15),(1742,Y-18)],GOLD,6,chosen)
            glow(1714,Y,120,EMBER,attack(dt,1.54)*.68)
        route=((762,Y),(620,Y),(672,y),(x+93,y))
        for i in range(4):stream(route,(dt-1.45)/.96-i*.25,chosen*(1-.74*j),c)
    scene.anchor()
    caption('直接偏好优化   DPO','用偏好比较直接调整模型，让它更倾向于人们选中的回答')

def rewards(scene):
    dt=scene.t-112.44
    lhs,cy=scene.center
    rhs=1428
    text('另一种偏好训练方法',960,119,41,ICE,500)
    a=e(0,.38,dt)
    for i in range(5):
        stream(((lhs,356),(lhs+188,167),(rhs-188,167),(rhs,356)),(dt-.33)/1.92-i*.2,a,ICE)
        stream(((rhs,548),(rhs-188,741),(lhs+188,741),(lhs,548)),(dt-1.38)/1.92-i*.2,a,GOLD)
    text('生成回答  →',960,300,42,ICE,530,a)
    text('←  评分反馈',960,605,42,GOLD,530,a)
    score=('.62','.75','.81','.91')[min(3,int(dt/.96))]
    mono('+0'+score,960,448,87,HONEY,e(1.38,1.8,dt),True)
    scene.anchor()
    veil(lhs,704,207,73,.93)
    text('语言模型',lhs,704,42,W,500)
    with g.layer(a):
        for j in range(4):
            with tr(rhs,446,1,dt*22+j*24):
                box(-94-j*4,-94-j*4,188+8*j,188+8*j,28,GOLD,.84-j*.14,2.8)
        glow(rhs,446,155,EMBER,.64+.25*wave(dt))
        for j in range(4):
            ht=35+21*j+12*sin(dt*6+j)
            box(rhs-61+34*j,494-ht,19,ht,5,GOLD,.97)
        text('奖励模型',rhs,704,42,GOLD,500)
    caption('基于人类反馈的强化学习   RLHF','先用偏好数据训练奖励模型，再用评分引导语言模型学习')

def frame(t):
    n=round(t*60)
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    low,amp=envelope()[n] if n<FRAMES[-1] else (.5*wave(t-102.36),.55+.36*wave(t-102.36,.24))
    scene=Campus(t,low,amp)
    scene.scene()
    if n<FRAMES[-1]:training(scene,n)
    elif t<107.64:supervised(scene)
    elif t<112.44:choose(scene)
    else:rewards(scene)
    return np.asarray(surface.makeImageSnapshot())
