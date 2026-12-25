"""Opening shot. All distances in 1920x1080 design pixels, t in seconds."""
from pathlib import Path
from math import pi, tau, sin, cos, exp, sqrt
from functools import lru_cache
from contextlib import contextmanager
import numpy as np
import skia as sk

Q='如何构建一个大模型？'
ANSWER=((16.56,'那就拆开我吧。'),(17.95,'我们从零开始，再造一个我。'))
KEYS=(5.42,5.65,6.01,6.19,6.48,6.73,7.10,7.35,7.55,7.98)
WHITE=0xf6f6f7
DIM=0xb2b3b6
BG=0x18191a
ACC=0x9abbff
def clamp(x): return max(0,min(1,x))
def u(a,b,t):return clamp((t-a)/(b-a))
def e(a,b,t):
    f=u(a,b,t)
    return f*f*(3-2*f)
def mix(a,b,m):return a+(b-a)*m
def color(c,a=1):return int(c)|(round(clamp(a)*255)<<24)
def paint(c,a=1,w=0):
    p=sk.Paint(Color=color(c,a),AntiAlias=True)
    if w:
        p.setStyle(sk.Paint.kStroke_Style)
        p.setStrokeWidth(w)
        p.setStrokeJoin(sk.Paint.kRound_Join)
        p.setStrokeCap(sk.Paint.kRound_Cap)
    return p
def box(x,y,w,h,r,c,a=1,l=0):
    cv.drawRoundRect(sk.Rect.MakeXYWH(x,y,w,h),r,r,paint(c,a,l))
def dot(x,y,r,c=WHITE,a=1,l=0):
    if a>0 and r>0:cv.drawCircle(x,y,r,paint(c,a,l))
def path(points):
    p=sk.Path().moveTo(*points[0])
    for pt in points[1:]:p.lineTo(*pt)
    return p
def line(pts,c=WHITE,w=2,a=1):cv.drawPath(path(pts),paint(c,a,w))
def glow(x,y,r,c,a):
    if a<=0:return
    p=sk.Paint()
    p.setShader(sk.GradientShader.MakeRadial((x,y),r,[color(c,a),color(c,a*.31),color(c,0)],[0,.47,1]))
    cv.drawCircle(x,y,r,p)
@contextmanager
def tr(x=0,y=0,s=1,ang=0):
    cv.save()
    cv.translate(x,y)
    if ang:cv.rotate(ang)
    if s!=1:cv.scale(s,s)
    yield
    cv.restore()
@contextmanager
def layer(alpha):
    if alpha<.999:cv.saveLayerAlpha(None,round(255*clamp(alpha)))
    yield
    if alpha<.999:cv.restore()
@lru_cache(None)
def face(weight):
    import os
    path=os.getenv("LLM_FONT", "C:/Windows/Fonts/NotoSansSC-VF.ttf")
    base=sk.Typeface.MakeFromFile(path)
    if not base:
        raise RuntimeError("Set LLM_FONT to the path of Noto Sans SC variable TTF.")
    v=sk.FontArguments.VariationPosition
    coords=v.Coordinates([v.Coordinate(int.from_bytes(b'wght','big'),weight)])
    return base.makeClone(sk.FontArguments().setVariationDesignPosition(v(coords)))
@lru_cache(None)
def font(size,b):
    f=sk.Font(face(b),size)
    f.setHinting(sk.FontHinting.kNone)
    f.setSubpixel(True)
    f.setLinearMetrics(True)
    f.setEdging(sk.Font.Edging.kAntiAlias)
    return f
def txt(word,x,y,sz,c=WHITE,b=450,mid=False,a=1):
    f=font(sz,b)
    width=f.measureText(word)
    if a>0:cv.drawString(word,x-width/2 if mid else x,y+sz*.367,f,paint(c,a))
    return width
def chevron(x,y,c=DIM,s=1):
    with tr(x,y,s):line([(-6,-3),(0,3),(6,-3)],c,2.1)
def codex(x,y,s=1,c=WHITE):
    # A generic terminal glyph keeps the public render independent of app files.
    with tr(x,y,5.4*s):
        box(-8.6,-8.6,17.2,17.2,5.5,c,1,1.25)
        line([(-4.5,-2.6),(-2,0),(-4.5,2.6)],c,1.5)
        line([(0,2.6),(4.4,2.6)],c,1.5)
def enter(t,start,length=.32,x1=.19,x2=.22):
    # y1 and y2 are both 1 in the two menu easing curves.
    x=u(start,start+length,t)
    if x==0 or x==1:return x
    lo,hi=0,1
    for i in range(15):
        b=(lo+hi)/2
        if 3*b*(1-b)**2*x1 + 3*b*b*(1-b)*x2+b**3 < x:lo=b
        else:hi=b
    return 1-(1-b)**3
def snappy(t,start,length=.2):return enter(t,start,length,.23,.32)
def panel(t):
    return enter(t,1.49)-enter(t,2.48)
def mic(x,y):
    box(x-6,y-15,12,20,6,DIM,1,2.2)
    p=sk.Path().moveTo(x-12,y-2).cubicTo(x-12,y+15,x+12,y+15,x+12,y-2)
    cv.drawPath(p,paint(DIM,1,2.2))
    line([(x,y+11),(x,y+16)],DIM,2.2)
def popup(w,h):
    sh=paint(0,.27)
    sh.setMaskFilter(sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle,15))
    cv.drawRoundRect(sk.Rect.MakeXYWH(-2,6,w+4,h),22,22,sh)
    p=sk.Paint(AntiAlias=True)
    p.setShader(sk.GradientShader.MakeLinear([(0,h-112),(0,h-70)],[color(0x2a2b2d),color(0x2d2f30)]))
    cv.drawRoundRect(sk.Rect.MakeXYWH(0,0,w,h),22,22,p)
    box(0,0,w,h,22,0x3a3b3c,1,1)
def menu(t):
    a=snappy(t,1.53)*(1-snappy(t,2.48))
    if a<=0:return
    items=['GPT-6.3 Astra','GPT-6.2 Astra','GPT-6.2 Sol','GPT-6.1 Terra','GPT-6.1 Sol','GPT-6 Astra','GPT-6 Sol','GPT-6 Luna','GPT-5.6 Luna']
    h=144+336*panel(t)
    with tr(1014,617.4-1.08*h,1.08),layer(a):
        popup(380,h)
        cv.save()
        cv.clipRRect(sk.RRect.MakeRectXY(sk.Rect.MakeXYWH(0,0,380,h),22,22),True)
        cv.translate(0,15*(1-panel(t)))
        txt('选择模型',17,25,19,0x969799,500)
        txt('默认',17,65,19,WHITE,530)
        txt('推荐模型集',17,92,18,0x949597,480)
        for i,name in enumerate(items):
            yy=134+43*i
            mouseY=(mousepos(t)[1]-99)/1.08
            hi=1-e(16,31,abs(mouseY-yy))
            if hi>0:box(6,yy-21.5,354,43,18,0x3b3c3d,hi)
            txt(name,17,yy,18.8,WHITE,470)
            if i==(0 if t>=2.38 else 1):
                line([(328,yy+1),(334,yy+7),(344,yy-7)],0xe2e3e4,1.55)
        box(369,24,9,417,4.5,0x6b6c6c)
        for y,d in [(17,-1),(469,1)]:
            cv.drawPath(path([(368,y),(377,y),(372.5,y+7*d)]).close(),paint(0x686a6b))
        cv.restore()
def effort(t):
    return ['高','极高','Max','Ultra'][round(3*e(3.35,4.10,t))]
stars=[
 (2.9,.7,.6,[(8,55),(23,65),(29,45),(50,37),(72,75),(87,69)]),
 (2.2,3.2,.8,[(18,25),(42,63),(56,68),(60,32),(82,28),(90,76)]),
 (1.7,1.2,1.,[(4,37),(13,72),(36,28),(48,43),(66,49),(78,62)])]
def slider(t):
    a=snappy(t,1.05)*(1-snappy(t,1.506))+snappy(t,2.52)*(1-e(4.58,4.79,t))
    if a<=0:return
    d=e(3.35,4.10,t)
    ultra=snappy(t,3.905,.30)
    held=e(3.28,3.37,t)-e(4.14,4.26,t)
    x=160+183*d
    h=144+36*enter(t,3.905)
    with tr(1014,617.4-1.08*h-15*panel(t),1.08),layer(a):
        popup(380,h)
        line([(25,21),(17,32),(23,32),(23,39),(33,27),(26,27),(26,21),(25,21)],0x9c9d9f,1.6)
        cv.drawArc(sk.Rect.MakeXYWH(342,21,18,18),-152,310,False,paint(0x9c9d9f,1,1.55))
        line([(342,22),(342,27),(347,27)],0x9c9d9f,1.6)
        model='GPT-6.3 Astra' if t>=2.38 else 'GPT-6.2 Astra'
        txt(effort(t),190,30,20,0x91ccff if effort(t)!='Ultra' else 0x9c56ff,580,True)
        txt(model,184,56,17,0xb4b4b5,470,True)
        xx=184+font(17,470).measureText(model)/2+7
        line([(xx,53),(xx+4,57),(xx,61)],0x999a9c,1.4)
        txt('使用额度消耗更快',190,92,17,0x979899,470,True,a=e(.48,1,ultra))
        with tr(0,h-180):
            box(18,126,345,36,18,0x424344)
            box(18,126,345,36,18,0x505152,1,.8)
            cv.save()
            cv.clipRRect(sk.RRect.MakeRectXY(sk.Rect.MakeXYWH(18,126,x-18+17,36),18,18),True)
            box(17,125,349,38,0,0x0285ff)
            p=sk.Paint(AntiAlias=True)
            dx=345*(t-4.33)/3
            p.setShader(sk.GradientShader.MakeLinear([(18+dx,144),(363+dx,144)],[color(z,ultra) for z in (0x1544d3,0x4058e8,0x746fff,0xa586ff,0xa46bff,0x8056f8,0x1544d3)],[0,.125,.23,.41,.58,.76,1],sk.TileMode.kRepeat))
            cv.drawRect(sk.Rect.MakeXYWH(17,125,348,38),p)
            glow(150+24*d,123,138,0xe1c8ff,.22*ultra)
            for period,phase,radius,points in stars:
                dy=-4.5*cos(pi*(t-3.905+phase)/period)
                for xi,yi in points:
                    dot(18+xi*3.45,126+yi*.36+dy,1.76*radius,WHITE,e(4.055,4.405,t)*(.3+.54*radius))
            cv.restore()
            for j in range(6):
                xx=37+j*61.2
                dot(xx,144,3,0x4da9ff if xx<x else 0x717373,1-ultra)
            dot(x,145,22,0,.12)
            dot(x,144,21-held*.5,0xffffff)
def mousepos(t):
    if 3.35<=t<=4.1:return 1014+1.08*(160+183*e(3.35,4.10,t)),578.52
    keys=[(0,891,628),(.26,891,628),(.94,1340,650),(1.13,1340,650),(1.44,1231,522),(1.56,1231,522),(2.04,1189,244),(2.51,1189,244),(3.22,1187,578.52),(3.35,1187,578.52),(4.10,1384,578.52),(4.29,1384,578.52),(4.54,1433,597),(5.09,674,572),(5.31,674,572),(5.72,709,607),(7.35,709,607),(8.72,1516,650),(9.1,1516,650),(9.62,1564,748)]
    for (a,x,y),(b,X,Y) in zip(keys,keys[1:]):
        if a<=t<=b:
            f=e(a,b,t)
            return mix(x,X,f)+.095*(Y-y)*sin(pi*f),mix(y,Y,f)-.095*(X-x)*sin(pi*f)
    return keys[-1][1:]
def cursor(t):
    a=(1-e(5.4,5.95,t)+e(7.3,7.65,t))*(1-e(9.1,9.44,t))
    if a<=0:return
    x,y=mousepos(t)
    hit=min(abs(t-j) for j in [1.05,1.49,2.38,3.31,5.13,9])
    if t>=9:dot(1520,653,23+82*(1-(1-u(9,9.4,t))**2),WHITE,.68*(1-e(9,9.4,t)),2.3)
    with tr(x,y,.89-.17*exp(-hit*hit/.002)):
        p=path([(0,0),(1,32),(9,24),(15,37),(21,34),(15,21),(27,21)]).close()
        cv.drawPath(p,paint(0x030308,a,3.6))
        cv.drawPath(p,paint(WHITE,a))
def compose(t,move):
    n=sum(t>=z for z in KEYS)
    with tr(0,move*337):
        if move<1:
            with layer(1-e(.0,.3,move)):
                box(384,464,1151,109,26,0x262729)
                box(411,488,20,13,2,WHITE,1,1.6)
                box(410,501,22,4,1.7,WHITE,1,1.4)
                txt('此计算机',443,496,21,WHITE,480)
                line([(571,504),(571,487),(578,487),(582,490),(591,490),(591,504),(571,504)],WHITE,1.7)
                line([(571,494),(591,494)],WHITE,1.5)
                txt('science_video',603,496,21,WHITE,480)
        box(364,529,1192,159,35,0x353638)
        box(364,529,1192,159,35,0x404142,1,1.3)
        if not move:
            if not n and t<5.13:txt('随心输入',384,571,24,0x747577)
            if t>=5.13 and (t<8.2 or t>8.65):
                pos=font(27,460).measureText(Q[:n])
                line([(385+pos,556),(385+pos,586)],WHITE,2.1)
        else:txt('和 Codex 一起工作',384,571,24,0x747577,a=move)
        line([(391,653),(409,653)],WHITE,2.4)
        line([(400,644),(400,662)],WHITE,2.4)
        txt('帮我批准',437,653,21,0xa5a6a7,490)
        label='GPT-6.3 Astra' if t>=2.38 else 'GPT-6.2 Astra'
        strength=effort(t)
        w=font(20,500).measureText(strength)
        if .77<t<4.65:box(1272-w,630,155+w,46,23,0x454648)
        txt(label,1406-w-font(20,500).measureText(label),653,20,WHITE,500)
        txt(strength,1413-w,653,20,0xa356ff if strength=='Ultra' else DIM,500)
        with tr(1462,653,.72):mic(0,0)
        scale=1-.19*exp(-((t-9.04)/.055)**2) if t>=9 else 1
        with tr(1520,653,scale):
            dot(0,0,23,WHITE if move else 0x2c67c5)
            if move:box(-7,-7,14,14,2,BG)
            elif not n:
                for j,h in enumerate([3,8,5,2]):line([(-8+j*5.4,-h),(-8+j*5.4,h)],WHITE,2.5)
            else:
                cc=WHITE
                line([(0,-10),(0,10)],cc,1.85)
                line([(-9,-1),(0,-10),(9,-1)],cc,1.85)
def shell():
    box(-640,-100,2760,1650,0,0x1c1d1e)
    box(-128,8,2170,1505,21,BG)
    box(-128,8,2170,1505,21,0x303132,1,1.2)
    box(1985,38,18,16,4,WHITE,1,1.6)
    line([(1998,44),(1998,51)],WHITE,1.6)
    with tr(-570,-20):
        box(0,-8,18,16,4,DIM,1,1.6)
        line([(6,-7),(6,7)],DIM,1.5)
        for x,k in [(60,1),(112,-1)]:
            line([(x+3*k,-6),(x-3*k,0),(x+3*k,6)],0x656668,1.7)
        for j,s in enumerate(['文件','编辑','视图','帮助']):txt(s,156+78*j,0,21,0xa1a1a3,500)
        txt('Codex',2,67,29,0xd6d6d8,700)
        chevron(116,68,s=.8)
        for j in range(3):line([(328+3*j,62+6*j),(346-3*j,62+6*j)],DIM,1.4)
        dot(390,67,8,DIM,1,1.5)
        line([(396,73),(401,78)],DIM,1.5)
        for j,s in enumerate(['新聊天','dot','代码审查','更多']):
            txt(s,39,139+j*49,21,0xcdcdcf,470)
        box(5,131,17,17,4,DIM,1,1.6)
        line([(12,141),(24,129)],DIM,2.3)
        codex(14,188,.216,DIM)
        for k in range(4):dot(9+k%2*10,281+k//2*10,3.5,DIM,1,1.3)
        for x,y in [(8,230),(8,244),(21,244)]:dot(x,y,2.5,DIM,1,1.5)
        line([(8,233),(8,241)],DIM,1.4)
        line([(21,241),(21,234),(16,230)],DIM,1.4)
        txt('项目',3,360,21,0x939496,530)
        txt('science_video',39,414,21,0xcdcdcf,470)
        line([(4,421),(4,405),(12,405),(16,409),(25,409),(25,421),(4,421)],DIM,1.6)
        txt('最近',3,494,21,0x939496,530)
    line([(1850,-20),(1866,-20)],WHITE,1.6)
    box(1920,-26,13,13,1,WHITE,1,1.6)
    for d in [-1,1]:line([(1990,-20+d*7),(2004,-20-d*7)],WHITE,1.6)
def desktop(t):
    drop=e(9.04,9.85,t)
    establish=1-e(.50,1.41,t)
    focus=1-establish-e(4.31,5.39,t)
    zoom=1-.274*establish+1.02*focus+.32*e(4.31,5.39,t)+.095*e(5.39,9,t)-.28*e(9,10.13,t)+.19*e(10.13,17.4,t)+.115*e(17.48,20.98,t)
    expand=e(1.42,1.82,t)-e(2.45,2.95,t)
    zoom-=.35*expand
    cx=960-236*establish+251*focus+15*e(17.5,21,t)
    cy=540+151*establish-12*focus+46*(e(4.31,5.39,t)-e(9,10.1,t))-94*e(9,10.13,t)+47*e(14,21,t)
    cy-=132*expand
    if t<1.42:
        cy=mix(713,795,1-establish)-540/zoom-132*expand
    cy-=41*(e(4.31,5.39,t)-e(9,10.1,t))
    with tr(960,540,zoom),tr(-cx,-cy):
        if t<1.2:
            with tr(0,-730),layer(1-e(.63,.99,t)):
                cv.scale(1,.956)
                shell()
        if drop<1:
            with layer((1-e(9.03,9.38,t))*(1-.94*focus)),tr(0,-drop*220):
                codex(960,-186,.85,0x595a5b)
                greeting='我们应该在 science_video 中做些什么？'
                w=txt(greeting,970,-80,43,WHITE,475,True)
                start=970-w/2+font(43,475).measureText('我们应该在 ')
                for xx in np.arange(start,start+font(43,475).measureText('science_video'),4.4):dot(xx,-54,.98,DIM)
        if t<11:
            with layer(1-e(9.32,10.4,t)):compose(t,drop)
        if drop>0:box(mix(351,1190,drop),mix(531,200,drop)-sin(pi*drop)*65,366,81,40,0x173e76,drop)
        n=sum(t>=z for z in KEYS)
        if n:txt(Q[:n],mix(384,1223,drop),mix(571,240,drop)-sin(pi*drop)*65,27+3*drop,WHITE,460)
        if focus:box(0,0,1920,1080,0,0x101012,.3*focus)
        menu(t);slider(t);cursor(t)
        if t>9.4:response(t)


# A ruled surface sampled along its depth. Waves move from left to right.
grid=np.linspace(-1,1,131)
def field(t):
    grow=e(9.68,11.27,t)
    fold=e(15.44,16.55,t)
    if grow<=0 or fold>=1:return
    wave=t-9.65
    twist=e(11.24,13.44,t)-e(14.64,16.54,t)
    f=grid
    h=np.exp(-2.35*f**2)
    span=530*(1-.95*fold)
    with tr(960-456*fold,600-112*fold):
        glow(0,0,355,0x4168ba,.13*grow*(1-fold))
        for j in range(38):
            z=(j-18.5)/19
            phase=3.3*wave-f*6+z*2
            bend=66*np.sin(phase)+34*np.sin(1.72*phase+wave*.87-3*z)
            osc=46*np.sin(f*6+z*1.44-wave*2.63)
            scale=(1+.115*z)
            x=f*span*scale+z*17*(1-fold)
            ribbon=h*(bend+osc)+z*54*np.cos(3*f-wave*1.61)+z*30+15*np.cos(5*f+z-wave*1.2)
            curve=phase*1.38+z*(pi-2.76)
            coil=(115+28*np.cos(wave*4-f*7))*np.sin(curve)*np.exp(-.85*f*f)
            y=mix(ribbon,coil,twist)*scale*(1-fold)
            intensity=np.clip((grow*2-f-1)*3,0,1)*np.clip((1-abs(f))*4,0,1)
            v=(.48+.27*np.cos(phase)+.22*np.sin(phase*2.1))*intensity
            v+=intensity*.47*np.exp(-((f+1.6-(wave*.83)%3.2)*6)**2)
            v+=intensity*twist*.18*(1+np.cos(curve))
            v*=(1-fold)*(.93+.17*z)
            for idx,tint in enumerate((0x698de1,0x86acff,0xa8caff,0xd2e6ff,0xffffff)):
                mask=(v>=.025+.19*idx)&(v<(.215+.19*idx if idx<4 else 3))
                if not mask.any():continue
                pts=list(zip(x[mask].tolist(),y[mask].tolist()))
                cv.drawPoints(sk.Canvas.kPoints_PointMode,pts,paint(tint,(.19+.185*idx)*(.78+z*.22),1.65+idx*.38+z*.3))
def response(t):
    a=e(9.43,9.91,t)
    done=e(16.14,16.53,t)
    with tr(354,393+(1-a)*32):
        if done<1:
            txt('正在思考',47,-1,29,0xa6a7ad,500,a=a*(1-done))
            k=((t-9.4)*.62)%1
            for i,ch in enumerate('正在思考'):
                txt(ch,47+i*29,-1,29,WHITE,500,a=exp(-((k*6-1-i)/1.05)**2)*a*(1-done))

        if done:
            txt('已思考 7 秒',45,-1,26,DIM,450,a=done)
            line([(195,-6),(201,0),(195,6)],DIM,2,done)
    field(t)
    for row,(start,words) in enumerate(ANSWER):
        if t<start-.1:continue
        baseline=475+row*69
        count=0
        for i,ch in enumerate(words):
            on=start+i*(.106 if row==0 else .088)+(.16 if row and i>6 else 0)
            k=e(on,on+.112,t)
            count+=e(on-.028,on+.067,t)
            if k>0:txt(ch,400+i*37,baseline+(1-k)*6,37,WHITE,470,a=k)
        dot(411+37*count,baseline,7.5,WHITE,e(start-.09,start,t)*(1-e(on,on+.12,t)))
def blossom():
    # Six tangent paths, in the local icon's 256-unit coordinate system.
    p=sk.Path().moveTo(-36.9,21.3).lineTo(-36.9,-64)
    p.arcTo(sk.Rect.MakeXYWH(43.3-56.5,-45-56.5,113,113),-120,131.5,False)
    return p
petal=blossom()
def mark(diameter,alpha,ang,draw):
    if alpha<=0:return
    with tr(960,540,diameter/256,ang):
        p=petal
        if draw<1:
            pm=sk.PathMeasure(p,False)
            out=sk.Path()
            pm.getSegment(0,pm.getLength()*draw,out,True)
            p=out
        for i in range(6):
            cv.drawPath(p,paint(0xf8fbff,alpha,15.2))
            cv.rotate(60)

def portal(t):
    # An uninterrupted forward move through the empty center of the mark.
    show=e(20.82,21.66,t)
    dive=u(23.63,24.95,t)
    z=exp(-3.41*dive**1.84)
    size=(354+72*e(20.84,23.64,t))/z
    if size<10500:mark(size,show,0,e(20.83,21.96,t))
def frame(t):
    global cv
    surface=sk.Surface(1920,1080)
    cv=surface.getCanvas()
    cv.clear(color(0x08090a))
    if t<21.28:
        fade=1-e(20.63,21.28,t)
        with layer(fade):
            cv.clear(color(BG))
            desktop(t)
    if t>20.84:portal(t)
    return np.asarray(surface.makeImageSnapshot())
