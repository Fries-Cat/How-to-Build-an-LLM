"""A constellation of anonymized Codex sessions and the closing conversation."""
from astra_finale import *
from astra_compute import warp,sample
from astra_orbit import globe
from pathlib import Path

TASKS=[
 ('research','帮我分析这组实验数据。','找到了两组变化趋势。',0),
 ('studio','Build a tiny solar system.','Drag a planet to change its orbit.',1),
 ('debug','这段代码为什么会报错？','循环访问了最后一个元素之后的位置。',2),
 ('math','フーリエ変換を図で説明して。','波を周波数ごとに分けてみよう。',3),
 ('climate','Plot the rainfall by month.','The highest rainfall was in June.',0),
 ('game','我想给女儿做一个小游戏。','用方向键，帮小船收集星星。',4),
 ('orbit','我想设计一颗小卫星。','先来看看它的轨道。',1),
 ('data','Visualiza los resultados.','Aquí tienes una comparación.',0),
 ('app','Can you build my first app?','Here is a working prototype.',2),
 ('sound','画出这个信号的波形。','两条曲线分别表示左右声道。',3),
 ('tools','帮我写一个文件分类工具。','先按文件类型分组。',2),
 ('physics','Simule une orbite elliptique.','Voici le mouvement de la planète.',1),
 ('study','帮我看懂这篇论文的数据。','我把关键结果画成了图。',0),
 ('notes','Make a study planner.','I added a calendar view.',2),
 ('audio','Compare these two signals.','The phase difference is visible here.',3)]
def window_header(w,h,project):
    box(0,0,w,h,24,0x191a1d)
    box(0,0,w,h,24,0x626e81,.86,2.3)
    g.codex(53,49,.48,W)
    txt('Codex',94,49,32,W,640)
    txt(project,237,49,25,D,450)
    line([(0,94),(w,94)],0x36383b,1.8)
    for k in range(3):dot(w-109+k*29,48,6,0x8b909d)
def compose(w,h):
    box(52,h-113,w-104,84,36,0x353638)
    text('+',91,h-73,32,W)
    txt('GPT-6.3 Astra',w-355,h-71,23,W)
    txt('Ultra',w-192,h-71,23,0xa567fa)
    dot(w-98,h-71,24,0x2463ab)
    line([(w-98,h-59),(w-98,h-83),(w-109,h-71)],W,2.5)
    line([(w-98,h-83),(w-87,h-71)],W,2.5)
def session(i,t):
    if i==100:
        title,ask,reply,what='birthday','想给妈妈做个生日网站。','花开的时候，祝福就会出现。',5
    elif i==101:
        title,ask,reply,what='universe','How do planets move?','Watch how their orbits differ.',1
    else:title,ask,reply,what=TASKS[i%len(TASKS)]
    window_header(1120,700,title)
    width=g.font(40,485).measureText(ask)+66
    box(1060-width,132,width,83,40,0x173e76)
    txt(ask,1093-width,173,40,W,485)
    txt(reply[:max(0,int((t+.09)*34))],62,281,34,W,445)
    a=e(.15,.72,t)
    if what==5:
        from astra_story_world import birthday
        birthday(t)
    elif what==4:
        for j in range(3):
            xs=np.arange(80,1051,5)
            p=np.stack((xs,493+j*23+7*np.sin(xs*.03+3*t+j)),axis=-1)
            spline(pairs(p),4,BLUE,.95-j*.26)
        for j in range(8):
            x=126+j*125
            y=376+29*sin(1.31*j+2*t)
            poly([(x+(9+10*(k%2))*cos(k*pi/5+.95),y+(9+10*(k%2))*sin(k*pi/5+.95)) for k in range(10)],GOLD,1)
        with tr(375+148*sin(t),475+8*sin(t*3),1,6*cos(t*3)):
            poly([(-91,-9),(88,-9),(56,23),(-47,23)],PINK,1)
            poly([(0,-105),(0,-20),(-68,-20)],W,1)
            poly([(9,-87),(9,-20),(58,-20)],GOLD,1)
    elif what==0:
        for j in range(12 if i==4 else 16):
            y0=532
            ht=(102+68*sin(j*.46+.7*i)+27*cos(j*2.17))*a
            if i==4:ht=194*a if j==5 else ht*.77
            box(75+(81 if i==4 else 61)*j,y0-ht,39,ht,4,0x75aff9 if j!=(5 if i==4 else 6) else GOLD)
        line([(70,535),(1056,535)],D,2)
    elif what==1:
        for j in range(4):
            r=100+j*90
            with tr(559,447,1,-5):
                g.cv.drawOval(sk.Rect.MakeXYWH(-r,-r*.25,2*r,.5*r),paint(BLUE,.79,2.2))
                p=t*(1.64-j*.29)+j*2.32
                dot(r*cos(p),r*.25*sin(p),12+j*2,[W,BLUE,PINK,C][j])
        spark(559,447,24)
    elif what==2:
        rows=['def build(items):','    results = []','    for item in items:','        results.append(process(item))','    return results']
        for j,row in enumerate(rows):
            mono(row[:max(0,int((t-j*.135)*57))],97,355+42*j,29,[PINK,ICE,C,GOLD,PINK][j])
    else:
        x=np.linspace(0,1,270)
        for j,c in enumerate([PINK,BLUE]):
            y=444+(59*np.sin(x*29+3*t+j)+34*np.sin(x*12-t-j))*a
            spline(pairs(np.stack([80+x*970,y],axis=-1)),5,c,.97)
    compose(1120,700)

@lru_cache(None)
def tile(i,mini):
    save=g.cv
    s=sk.Surface(336 if mini else 1120,210 if mini else 700)
    g.cv=s.getCanvas();g.cv.clear(0)
    if mini:g.cv.scale(.3,.3)
    session(i,1.78+i*.2)
    g.cv=save
    return s.makeImageSnapshot()

def card(cx,cy,w,i,tilt=0,a=1,live=None):
    h=w*.625
    if w<4 or a<=.005 or cx<-w or cx>1920+w or cy<-h or cy>1080+h:return
    if live is None:
        img=tile(i%len(TASKS),w<487)
    else:
        save=g.cv
        s=sk.Surface(1120,700)
        g.cv=s.getCanvas();g.cv.clear(0)
        session(i,live)
        g.cv=save
        img=s.makeImageSnapshot()
    q=[(cx+dx*w*.5,cy+dy*h*.5*(1+tilt*dx)-tilt*dx*w*.11) for dx,dy in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    if w>400:
        poly([(x+8,y+13) for x,y in q],0x000000,.37*a)
    warp(img,q,a)

@lru_cache(None)
def memory(n):
    from film import frame
    saved=g.cv
    try:
        image=frame(n*6).copy()
    finally:
        g.cv=saved
    small=cv2.resize(image,(520,293),interpolation=cv2.INTER_AREA)
    return sk.Image.fromarray(small,colorType=sk.ColorType.kBGRA_8888_ColorType)

def bubble(s,y,sz=35):
    width=g.font(sz,480).measureText(s)+67
    box(1640-width,y-40,width,80,38,0x173e76)
    txt(s,1672-width,y,sz,W,480)
def compose_final(t):
    y=874
    box(282,y,1356,171,40,0x343537)
    box(282,y,1356,171,40,0x424346,1,1.5)
    n=sum(t>=k for k in (166.44,166.63,166.85,167.08)) if t<167.61 else 0
    if n:txt('合作愉快'[:n],314,y+52,38,W,500)
    else:txt('和 Codex 一起工作',314,y+52,29,0x81838a)
    if n and t<167.61:line([(316+n*38,y+32),(316+n*38,y+75)],W,2.3)
    text('+',327,y+125,39,W)
    txt('帮我批准',387,y+124,24,D)
    txt('GPT-6.3 Astra',1235,y+125,24,W,490)
    txt('Ultra',1413,y+125,24,0xab66fa)
    g.mic(1513,y+125)
    dot(1587,y+125,29-5*exp(-((t-167.61)*20)**2),0x286bcf)
    line([(1587,y+139),(1587,y+110),(1573,y+124)],W,2.8)
    line([(1587,y+110),(1601,y+124)],W,2.8)
    if 166.28<t<167.96:
        f=e(166.85,167.52,t)
        with tr(1347+240*f,837+165*f,1.02-.16*exp(-((t-167.61)*26)**2)):
            p=g.path([(0,0),(1,32),(9,24),(15,37),(21,34),(15,21),(27,21)]).close()
            g.cv.drawPath(p,paint(0,.92,4))
            g.cv.drawPath(p,paint(W,.93))

def conversation(t,story=False):
    window_header(1920,1080,'science_video')
    if not story:text('如何构建一个大模型？',960,47,33,W,530)
    # All four beats fit in one viewport. Nothing reflows when the message arrives.
    bubble(g.Q,187,39)
    g.codex(308,302,.64,W)
    txt('我们把答案做成了这条视频。' if story else '《如何构建一个大模型？》样片已导出。',360,302,40,W,515)
    for j,n in enumerate((241,317,883,1282,1434)):
        x=282+j*274
        g.cv.save()
        r=sk.Rect.MakeXYWH(x,367,260,146.25)
        g.cv.clipRRect(sk.RRect.MakeRectXY(r,13,13),True)
        g.cv.drawImageRect(memory(n),r,sample)
        g.cv.restore()
        box(x,367,260,146.25,13,0x75839c,.43,1.4)
    txt('如何构建一个大模型.mp4',282,568,31,W,490)
    txt('02:50    ·    1920 × 1080    ·    60 fps',707,568,28,D,450)
    if t>=167.61:bubble('合作愉快',677,43)
    if t>=168.13:
        g.codex(310,785,.70,W)
        txt('合作愉快。'[:min(5,1+int((t-168.13)/.105))],373,786,48,W,525)
    compose_final(t)

def wall(t,story=False):
    dt=t-150.36
    box(0,0,1920,1080,0,0x030811)
    glow(920,490,1100,0x204789,.55)
    # Layered, curved gallery with a moving camera and a central opening.
    if t<154.2:
        with g.layer(1-e(152.65,154.2,t)),tr(960,535,1-.57*e(150.36,154.2,t)),tr(-960,-535):
            globe(t)
    alpha=e(152.2,154.44,t)
    pull=e(159.2,163.44,t)
    if alpha>.005:
        w=421-261*pull
        for j in range(-6,7):
            for k in range(-8,9):
                if j==k==0:continue
                x=(k*1.109+.13*sin(j*2)+.2*sin(dt*.71)) * w
                y=(j*.748+.07*cos(k*1.82)+.145*sin(dt*.58))*w
                a=alpha*(.40+.42*pull)*(.85+.14*sin(j+k))
                card(960+x,540+y,w*(1-.11*abs(x)/1160),j*11+k*7,.17*x/1040,a)
    for i in range(6):
        age=dt-i*.48
        if age<0:continue
        a=e(0,.41,age)
        side=1 if i%2 else -1
        x=960+side*(619+36*sin(age*.63)+(e(154,155.3,t)*650))
        y=186+i//2*354
        w=(430+34*i)*a
        if t<154.4:
            stream(((960,540),(960+(x-960)*.33,540),(x,y),(x,y)),age/.96,a*(1-e(152.3,154.4,t)))
        with tr(960,540,a),tr(-960,-540):card(x,y,w,i,.11*side,1-e(154,155.3,t))
    for j,i in enumerate((5,101,12,100) if story else (5,1,0,3)):
        age=t-(153.48+j*1.92)
        if age<0 or age>2.64:continue
        motion=e(0,.58,age)
        leave=e(1.69,2.64,age)
        a=motion*(1-leave)
        side=1 if j%2 else -1
        x=960+side*(1078*(1-motion)-1285*leave+82*cos(age*1.6))
        y=535+66*sin(age*1.72)
        w=870+262*motion+611*leave
        card(x,y,w,i,(x-960)/5600,a+.02,age)
    if t>161:
        a=e(161,162.82,t)
        h=e(163.2,165,t)
        width=169+345*a+1406*h
        with tr(960,540,width/1920),tr(-960,-540):
            conversation(t,story)

def windows(t,story=False):
    if t<165:wall(t,story)
    else:
        conversation(t,story)
        box(0,0,1920,1080,0,0x000000,e(169.27,170.36,t))
