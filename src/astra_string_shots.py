"""One example followed through the four phrases of the string section."""
from astra_training_v2 import *
from math import log
MINT=0x93e2f7
def light(x,y,pink=False,r=10,a=1):
    c=PINK if pink else BLUE
    glow(x,y,r*8,c,.43*a)
    glow(x,y,r*3.1,c,.89*a)
    dot(x,y,r,c,a)
    dot(x,y,r*.61,W,a)

def flow(path,t,offset,speed,pink=False,alpha=1):
    if alpha<=.01:return
    phase=(t-offset)/speed
    if phase<0:return
    q=phase%1
    c=PINK if pink else ICE
    for j in range(4):
        a=art.cubic(*path,max(0,q-.12+.03*j))
        b=art.cubic(*path,max(0,q-.09+.03*j))
        line([a,b],c,1.5+j*.7,(j+1)*.23*alpha)
    light(*art.cubic(*path,q),pink,6,alpha)

def predict(t,low,amp,clock=None,draw_model=True):
    if t<.36:
        # Connect the city to the first sample by tracking the model.
        with tr(960,475,1+1.8*e(0,.49,t)),tr(-960,-475):
            sky(87.,960,475,amp)
            model(87+t,960,475,61,low,amp,1)
        flash(960,475,exp(-7*t),1.55)
    if t<.36:return
    dt=t-.36
    # Swing into profile and follow the activation out towards three candidates.
    cam=e(.36,2.23,t)
    zoom=1.015-.095*cam+.055*e(2.4,3.84,t)
    with tr(960+112*(1-cam)-32*cam,457,zoom),tr(-960,-457):
        x=786
        y=441
        for j in range(15):
            h=(j-7)*5.5
            curve=((403,y+h*.42),(504,y+h*.45),(603,y+2.8*h),(755,y+2.7*h))
            art.arc(curve,1,C,1.6,.49 if j==7 else .32)
            if j%4==3:flow(curve,dt,.03*j,.72)
        text('天空是',262,y,82,W,530)
        text('前文',259,y+97,31,D,440)
        for i,(token,p) in enumerate([('灰',55),('蓝',20),('其他',25)]):
            a=e(.82+i*.17,1.46+i*.17,t)
            if a<=0:continue
            Y=y+(i-1)*(237+14*cam)
            x1=1464
            for k in range(-8,9):
                h=k*p*.12
                route=((832,y+(i-1)*42+h*1.35),(1170,y+(i-1)*39+h*1.3),
                     (1147,Y+h),(x1,Y+h*.15))
                art.arc(route,a,ICE if k==0 else BLUE,2.5 if k==0 else 1.3,.74 if k==0 else .39)
                if k%4==0:flow(route,t,.88+.24*(i+k/4+2),1.2,False,e(.66,1,a))
            if a>.74:
                opacity=e(.74,1,a)
                beam(x1,Y,6,opacity)
                text(token,1583,Y,64 if i<2 else 47,PINK if i==1 else W,525,opacity)
                mono(str(p)+'%',1685,Y,57,PINK if i==1 else ICE,opacity)
                line([(1535,Y+65),(1535+248*p/55,Y+65)],BLUE,5,opacity)
        if draw_model:model(87+t if clock is None else clock,x,y,127+39*(1-cam),low,amp,1)
    text('候选概率示例',1560,798,28,D,430,e(1.68,1.99,t))

def loss(t,low,amp):
    # The unmasked word in the example determines where to read -log(p).
    with tr(960,440,1.09-.12*e(0,1.3,t)+.052*e(1.4,3.84,t)),tr(-960,-440):
        text('天空是',840,118,78,W,530)
        text('蓝',996,118,78,PINK,580)
        txt('色的。',1035,118,78,W,530)
        txt('原文',558,121,31,D,445)
        glow(996,120,152,PINK,.26+.19*attack(t,0))
        x0,x1,y=363,1557,712
        def point(p):return x0+(x1-x0)*p,y+145*log(p)
        line([(x0,238),(x0,y),(x1+54,y)],C,1.8,.65)
        text('损失',x0-78,237,35,D)
        for i in range(6):
            X=x0+(x1-x0)*i/5
            line([(X,y),(X,y+13)],C,2,.72)
            if i:line([(X,y),(X,259)],C,1,.17)
            mono(str(i*20)+'%',X,y+49,35,PINK if i==1 else ICE,1,True)
        for j in (1,2,3):
            Y=y-145*j
            line([(x0,Y),(x1,Y)],C,1,.23)
            mono(str(j),x0-38,Y,33,D,1,True)
        text('概率',x1+108,y,31,D)
        f=fast(t,0,.94)
        points=[point(p) for p in np.geomspace(.04,.04+.96*f,144)]
        glowline(points,3.5,.95)
        xp,yp=point(.2)
        progress=e(.48,1.44,t)
        yt=y+progress*(yp-y)
        line([(xp,y),(xp,yt)],PINK,3.6)
        light(xp,yt,True,12+low*3)
        if progress==1:
            line([(xp,yp),(xp-(xp-x0)*e(1.44,1.92,t),yp)],PINK,2.8)
            dot(xp,yp,18+21*attack(t,1.44),PINK,.83,1.6)
        a=e(1.06,1.42,t)
        txt('模型给「蓝」的概率',1015,307,36,ICE,450,a=a)
        mono('20%',1383,307,49,PINK,a)
        b=e(1.44,1.83,t)
        mono('−ln(0.20)',1015,417,58,ICE,b)
        mono('= 1.61',1332,417,61,PINK,b)
        if t>=1.44:
            for j in range(3):
                i=(t-1.44+j*.32)%.96/.96
                p=.2+.8*i
                beam(*point(p),4, .69*sin(pi*i))
    flash(999,105,.6*attack(t,0),.93)

@lru_cache(None)
def nodes():
    a=np.linspace(-1,1,17)
    b=np.linspace(-1,1,11)
    y,z=np.meshgrid(a,b)
    mesh=np.stack((y.ravel(),z.ravel()),axis=1)*[218,160]
    return np.array([np.column_stack((np.full(len(mesh),x),mesh)) for x in np.linspace(-673,673,13)])

def gradients(t,low,amp):
    # Track the gradient from the loss at the output, through successive layer planes.
    q=e(0,3.84,t)
    az=.55-1.04*q
    el=.27+.18*sin(pi*q)
    dist=2350+260*sin(pi*q)
    m=rot(az,el)
    def project_grid(p):
        r=p@m
        return r[...,:2]*(2010/(dist+r[...,2:]))+[960+124*(q-.5),421]
    v=project_grid(nodes())
    r=np.clip((t-.22)/.24,0,12)
    ix=12-r
    centers=v[:,93]
    for i in range(12):
        for k in (21,51,76,93,110,135,165):
            a,b=v[i,k],v[i+1,k]
            line([a,b],C,1.25,.35)
    for i in (range(13) if az>0 else reversed(range(13))):
        active=exp(-((i-ix)/.94)**2)
        passed=clamp((i-ix)*2)
        ink=PINK if passed or active>.45 else BLUE
        corners2=pairs(v[i,[0,16,186,170,0]])
        poly(corners2,ink,.045+.17*active)
        spline(corners2,1.5+active*2,ink,.61+.35*active)
        grid=v[i].reshape(11,17,2)
        lines(grid[::2,[0,16]],1,ink,.3)
        lines(grid.swapaxes(0,1)[::2,[0,10]],1,ink,.3)
        batch(pairs(v[i]),2.6+active*2.8,PEARL if ink==PINK else ICE,.64+.3*active)
    # Each 240ms string subdivision carries a group of reverse signals one layer.
    i=max(1,int(np.ceil(ix)))
    frac=i-ix
    a=v[i]
    b=v[i-1]
    c=a*(1-frac)+b*frac
    lines(np.stack((a[::3],c[::3]),axis=1),1.95,PINK,.68)
    batch(pairs(c),5,PEARL,.95)
    here=c[93]
    light(*here,True,14+low*4)
    glow(*here,215,PINK,.24+.23*amp)
    for j in range(4):
        x1=here[0]+16+9*j
        line([(x1,here[1]),(x1+60,here[1])],PINK,1.5,.45)
    for i,label in ((0,'输入端'),(12,'输出端')):
        x,y=centers[i]
        text(label,x,807,33,ICE,460)
    X=here[0]
    text('梯度',X,104,42,PINK,530)
    line([(X,148),(X,186)],PINK,1.6,.83)
    dot(X,186,3.5,PEARL)
    if t<.8:flash(*centers[-1],attack(t,0),1.12)
    if t>=3.10:glow(*centers[0],280,PINK,.5*attack(t,3.1))

def update(t,low,amp,local=False):
    # Illustrative loss surface over two parameter directions, with one descent step.
    q=e(0,3.84,t)
    step=e(.72,2.42,t)
    az=-.74+.95*q
    el=.49+.18*sin(q*pi)
    M=rot(az,el)
    dist=1920+243*q
    def surface(x,z):
        y=200-308*(x*x+z*z)
        a=np.stack([x*632,y,z*632],axis=-1)@M
        return a[...,:2]*(1560/(dist+a[...,2:]))+[1000,473]
    k=np.linspace(-1.33,1.33,57)
    x,z=np.meshgrid(k,k)
    v=surface(x,z)
    for i in reversed(range(len(k))):
        bold=i%4==0
        for row in (v[i],v[:,i]):
            if local:
                row=row[k**2+k[i]**2<1.30**2]
                if len(row)<2:continue
            spline(pairs(row),1.5 if bold else 1,BLUE if not bold else ICE,.30 if not bold else .57)
    theta=np.linspace(0,tau,169)
    for j in range(8):
        r=.16+.16*j
        ring=surface(r*np.cos(theta),r*np.sin(theta))
        spline(pairs(ring),1.25,BLUE,.58)
    start=np.array([-1.12,-.26])
    dest=.44*start
    a=surface(*start)
    b=surface(*dest)
    path=surface(*np.linspace(start,start+step*(dest-start),64).T)
    glowline(pairs(path),4.4,.98)
    x,y=path[-1]
    glow(x,y,190,PINK,.25)
    light(x,y,True,13+3*amp)
    dot(*a,12,PINK,.96,2)
    line([a,(a[0],a[1]-67)],PEARL,2,.87)
    glow(a[0],a[1]-102,106,BG,.87)
    text('更新前',a[0],a[1]-102,35,W,490)
    if t>=2.4:
        dot(*b,23+35*attack(t,2.4),PINK,.76,2.2)
        glow(b[0]+100,b[1]+59,102,BG,.94*e(2.4,2.6,t))
        text('更新后',b[0]+100,b[1]+59,35,PEARL,520,e(2.4,2.6,t))
    if not local:
        shade(0,258,0,65,BG,.86)
        shade(0,738,0,881,BG,.96)
    # This example shows the target probability, and loss on this same example.
    loss1,loss2=-log(.2),-log(.36)
    moved=1-(1-.56*step)**2
    value=loss1+(loss2-loss1)*moved/(1-.44**2)
    with tr(1020,137):
        glow(0,0,243,BG,.9)
        txt('「蓝」的概率',-442,0,40,ICE,485)
        mono(f'{exp(-value)*100:.0f}%',-151,0,63,PINK)
        txt('损失',99,0,40,ICE,485)
        mono(f'{value:.2f}',221,0,63,PINK)

def sequence(scene,t,low,amp,clock=None):
    if scene==0:predict(t,low,amp,clock)
    else:(predict,loss,gradients,update)[scene](t,low,amp)
    heading,sub=[
        ('预测','根据前文，预测下一个 token 的概率分布'),
        ('计算损失','原文里是「蓝」。模型给它的概率越低，损失越大'),
        ('反向传播','从输出端往回，逐层计算损失对参数的梯度'),
        ('更新参数','这里用梯度下降法调整参数，让这个样本的损失降低')][scene]
    shade(0,792,0,907,BG,.92)
    caption(heading,sub)
