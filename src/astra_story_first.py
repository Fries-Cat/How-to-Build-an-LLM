"""Opening scene with synchronized UI interactions."""
from astra_continuous import *

def start(t):
    # Subtle cursor easing on flights, with no change to the drag or click cues.
    stars=g.stars
    pos=g.mousepos
    def motion(t):
        for a,b in [(.26,.94),(1.56,2.04),(2.51,3.22),(4.54,5.09),(7.35,8.72)]:
            if a<t<b:
                f=(t-a)/(b-a)
                return pos(t+(b-a)*.035*sin(pi*f)**2)
        return pos(t)
    g.mousepos=motion
    g.stars=stars+[(1.45,1.1,.73,[(3,25),(12,29),(37,44),(47,81),(60,16),(71,42),(86,31)])]
    try:im=g.frame(t)
    finally:g.mousepos,g.stars=pos,stars
    if t<10.27 or t>=16.19:return im
    canvas=sk.Surface(1920,1080)
    g.cv=canvas.getCanvas()
    g.cv.drawImage(sk.Image.fromarray(im,colorType=sk.ColorType.kBGRA_8888_ColorType),0,0)
    for j,(s,x) in enumerate([('拆解模型',630),('演示训练',960),('连接世界',1290)]):
        age=t-(10.54+1.92*j)
        a=e(-.23,.12,age)*(1-e(15.77,16.19,t))
        if a<=0:continue
        done=e(1.31,1.7,age)
        text(s,x+24,924,33,ICE,490,a)
        dot(x-77,924,10,BLUE,a,1.7)
        dot(x-77,924,5,ICE,a*(.65+.35*cos(age*6)))
        if j<2:line([(x+135,924),(x+204,924)],BLUE,1.5,.52*done*a)
    return np.asarray(canvas.makeImageSnapshot())
