"""One model, one training step, then demonstrations and preference alternatives."""
from astra_continuous import *

def ribbon(route,t,c,start=0,period=1.44,strands=5,reverse=False):
    for j in range(strands):
        k=j-(strands-1)/2
        pts=[(x,y+k*w) for (x,y),w in zip(route,(2,15,14,2))]
        if reverse:pts=pts[::-1]
        art.arc(pts,1,c,1.6,.38)
        age=t-start-j*.12
        if age<0:continue
        f=(age/period)%1
        tail=[art.cubic(*pts,max(0,f-h*.015)) for h in range(8)]
        spline(tail,2.6,c,.85)
        x,y=tail[0]
        glow(x,y,32,c,.57)
        dot(x,y,6,c);dot(x,y,3,W)

def update(scene):
    t=scene.t-102.36
    x,y=scene.center
    # Probability and negative log-likelihood use the same target on the same sample.
    p=e(3.84,4.80,t)
    v=.12+.32*p
    back=1.92<=t<3.84
    a=1-e(5.55,5.76,t)
    color=PINK if back else GOLD if t>=3.84 else ICE
    with g.layer(a):
        txt('训练文本示例',870,168,36,ICE,475)
        txt('窗外下起了小',868,276,76,W,530)
        txt('雨',1324,276,76,HONEY,570)
        txt('。',1400,276,76,W,530)
        line([(1326,338),(1397,338)],GOLD,4.1)
        ribbon(((x+75,y),(768,y),(677,555),(836,555)),t,color,1.92 if back else 0,.96,7,back)
        for j,(label,number,c) in enumerate([('预测「雨」的概率',f'{v:.0%}',ICE),('损失',f'{-np.log(v):.2f}',PINK)]):
            xx=870+j*477
            txt(label,xx,473,38,c,505)
            mono(number,xx-7,580,100,W)
            box(xx,679,355,7,3,0x293242)
            span=355*(v if not j else -np.log(v)/3)
            box(xx,679,span,7,3,c)
            dot(xx+span,682,7,c)
        line([(1247,470),(1247,694)],BLUE,1,.44)
        heading,detail=[
            ('前向传播与计算损失','我给原文里的「雨」分配的概率越低，损失越大'),
            ('反向传播','从损失出发，逐层计算每个参数的梯度'),
            ('更新参数','沿着梯度调整参数，再看同一句话，「雨」的概率提高了')
        ][min(2,int((t+.004)/1.92))]
        caption(heading,detail)
    scene.anchor()
    if 1.92<=t<4.80:
        mat=rot(.58+.18*(scene.t-57)+.22*sin(scene.t*.41),1.06+.105*sin(scene.t*.38))
        offset=1-2*((t-1.92)/1.92 if back else 1-p)
        grid=noise()[0]
        plane=grid[abs(grid[:,0]-offset)<.07]@mat
        pts=plane[:,:2]*scene.size/(1+.085*plane[:,2:])+[x,y]
        batch(pairs(pts),5.3,color,.96)
        glow(x+scene.size*offset,y,190,color,.33)

def demonstration(scene):
    t=scene.t-108.12
    x,y=scene.center
    a=1-e(3.30,3.69,t)
    with g.layer(a):
        for j,(tag,content) in enumerate([('问题','为什么会下雨？'),('示范回答','云里的小水滴越聚越大，')]):
            yy=255+286*j
            c=GOLD if j else ICE
            f=e(.48*j-.15,.48*j+.12,t)
            txt(tag,903,yy-90,36,c,480,a=f)
            line([(1094,yy-90),(1719,yy-90)],c,1.45,.56*f)
            txt(content,903,yy,54 if j else 62,HONEY if j else W,525,a=f)
            if j:txt('落下来就成了雨。',903,yy+84,54,HONEY,525,a=f)
            if f>.01:ribbon(((861,yy),(697,yy),(690,y),(x+86,y)),t,c,j*.48,1.44,4)
        caption('监督微调   SFT','用问题和示范回答，教我遵循指令')
    scene.anchor()

def preference(scene):
    t=scene.t-111.96
    x,y=scene.center
    # One comparison branches into two alternative training methods.
    picked=e(.85,.98,t)
    a=e(.33,.84,t)
    veil(960,151,1200,262,.96)
    text('为什么会下雨？',960,102,48,W,550)
    for j,(cx,label) in enumerate([(499,'A    云滴越聚越大，落下就成了雨。'),(1421,'B    下雨是一种天气现象。')]):
        if not j:
            box(102,177,792,89,42,0x51391d,.83*picked)
            line([(808,218),(822,232),(848,203)],GOLD,5.4,picked)
        text(label,cx-26 if not j else cx,219,39,HONEY if not j and picked>.3 else W,500,1-.57*j*picked)
    text('人类偏好',960,341,33,ICE,480,a)
    text('A  >  B',960,406,51,GOLD,570,picked)
    with g.layer(a):
        for side in (-1,1):
            outer=960+side*570
            c=ICE if side<0 else GOLD
            veil(outer,555,546,339,.88)
            if side<0:
                text('DPO',outer,415,63,c,590)
                text('直接偏好优化',outer,493,37,W,500)
                text('直接学习人们更偏好哪个回答',outer,736,34,ICE,480)
            else:
                text('RLHF',outer,415,63,c,590)
                text('基于奖励模型的强化学习',outer,493,36,W,500)
                text('先训练奖励模型，再用评分反馈',outer,736,34,HONEY,480)
            route=((960+side*121,399),(outer+side*180,184),(outer+side*617,601),(outer,603))
            ribbon(route,t,c,.96,1.15,4)
            route=((outer,603),(outer-side*125,603),(960+side*272,624),(960+side*84,624))
            ribbon(route,t,c,2.11,.96,4)
            if side<0:
                for j in range(2):
                    xx=outer+(2*j-1)*45
                    box(xx-32,570,64,67,14,0x122441)
                    box(xx-32,570,64,67,14,c,.95 if not j else .53,2)
                    mono('AB'[j],xx,603,42,c if not j else D,1,True)
            else:
                glow(outer,603,109,EMBER,.64)
                box(outer-91,568,182,70,18,0x332819)
                box(outer-91,568,182,70,18,GOLD,.79,2)
                mono('+0.91',outer,603,46,HONEY,e(1.92,2.12,t),True)
                text('示例评分',outer,603,30,HONEY,500,1-e(1.90,2.10,t))
        caption('两种偏好训练方法','同一组人类偏好，可以用两种方式教我回答')
    scene.anchor()

def frame(t):
    s=sk.Surface(1920,1080)
    g.cv=s.getCanvas();g.cv.clear(color(BG))
    scene=Campus(t,.5*wave(t-102.36),.55+.36*wave(t-102.36,.24))
    q=e(111.43,112.40,t)
    x,y=scene.center
    scene.center=(x+(960-x)*q,y+(623-y)*q)
    scene.size=scene.size*(1-q)+99*q
    background(t,1,scene.amp)
    sky(t,*scene.center,scene.amp,scene)
    veil(1250,452,975,593,.84*(1-q))
    veil(*scene.center,390,358,.72)
    if t<108.12:update(scene)
    elif t<111.96:demonstration(scene)
    else:preference(scene)
    return np.asarray(s.makeImageSnapshot())
