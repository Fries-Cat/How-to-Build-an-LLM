"""A small site inside the gallery, followed by the opening question."""
from astra_many import *

def birthday(t):
    box(65,337,990,218,20,0xffefde)
    g.cv.save()
    g.cv.clipRRect(sk.RRect.MakeRectXY(sk.Rect.MakeXYWH(65,337,990,218),20,20),True)
    for side in [-1,1]:
        for j,(x,y,r) in enumerate([(351,148,71),(271,51,44),(459,44,79),(461,199,52),(243,201,39)]):
            size=.24+.76*e(.02+.05*j,.63+.05*j,t)
            with tr(560+side*x,337+y,r*size/60,side*(j*33+t*6)):
                c=[0xf58175,0xf7ad42,0xce4871,0xf9ad75,0xf890a2][j]
                for k in range(10):
                    with tr(0,0,1,k*36):
                        g.cv.drawOval(sk.Rect.MakeXYWH(-15,-59,30,53),paint(c,.86))
                        line([(0,-6),(0,-33)],0xffe7a9,1.7,.65)
                dot(0,0,14,0x934456)
                dot(0,0,9,0xffcc62)
    text('妈妈，生日快乐！',574,436,54,0x943854,625,e(.41,.78,t))
    text('愿你每天都开心',560,497,26,0xb76550,480,e(.56,.92,t))
    g.cv.restore()

def frame(t):
    s=sk.Surface(1920,1080)
    g.cv=s.getCanvas()
    g.cv.clear(color(BG))
    if t<150.36:globe(t)
    else:windows(t,True)
    return np.asarray(s.makeImageSnapshot())
