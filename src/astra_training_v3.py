"""V3. Vocal entrance at 56 seconds and continuous inflow over the strings."""
from astra_training_v2 import *
from astra_string_shots import sequence
import astra_cues as prior
CUES=[90.84,93.72,96.60,99.48,102.36]
FRAMES=[round(t*60) for t in CUES]
class Inflow:
    def __init__(self,t,low,amp):
        self.t=t
        self.amp=amp
        self.low=low
        self.dt=t-JOIN
        self.drive=e(86.76,90.84,t)
        self.dive=e(90.12,90.84,t)
        self.size=61+26*self.drive+81*self.dive
        self.center=(960-68*self.dive,475-34*self.dive)

    def project(self,p,t):
        if t<86.76:return project(p,t)
        m,d=survey_camera(t)
        q=p@m@rot(.205*self.drive,-.29*self.drive)
        k=1480/np.maximum(160,d-1350*self.drive-2190*self.dive+q[:,2])
        return q[:,:2]*k[:,None],k
    def dim(self):
        box(0,0,1920,1080,0,BG,.34*e(85.1,86.92,self.t)+.18*self.dive)
    def sinks(self,v,origin,prev):
        # Extend the curves to the moving silhouette of the rotating model.
        t=self.t
        m=rot(.58+.18*(t-57)+.22*sin(t*.41),1.06+.105*sin(t*.38))
        cube=corners@m
        scale=self.size*(1+.028*self.low+.035*attack(t,87.))
        hull=cube[:,:2]*scale/(1+cube[:,2:]*.085)
        edge=hull[edges[:,1]]-hull[edges[:,0]]
        normals=edge[:,::-1]*[1,-1]
        normals/=np.maximum(1e-5,np.linalg.norm(normals,axis=1,keepdims=True))
        normals=np.vstack((normals,-normals))
        unit=v/np.linalg.norm(v,axis=1,keepdims=True)
        radius=np.min(np.max(hull@normals.T,axis=0)/np.maximum(1e-5,unit@normals.T),axis=1)
        p=origin+unit*radius[:,None]
        return prev+(p-prev)*e(85,86.7,t)

    def rush(self,along,phase,focus,f):
        t=self.t
        a=e(85.01,85.87,t)
        if not a:return
        # The leaders complete their paths at the downbeat. Additional pulses run
        # along the connected part of each strand, never outrunning its leader.
        freq=phase[:,0]
        selected=(freq<.46)|focus
        seed=(freq*143.819)%1
        lead=(seed<.26)|focus
        beat=(t-87)/.24
        # Stagger notes across eight groups; arrivals stay on string subdivisions.
        group=np.floor(seed*8)
        q=((beat-group)%8)/8
        def pulse(p,mask,gain):
            w=p[:,None]*f
            coords=along(w)
            strength=gain*(.80+.20*self.amp)
            for j in range(4):
                hi=along(np.maximum(0,w-j*.025))
                lo=along(np.maximum(0,w-(j+1)*.025))
                trail=np.stack((lo,hi),axis=1)[mask]
                lines(trail,3.3-.46*j,ICE,(.72-.16*j)*strength)
            batch(pairs(coords[mask]),12.5,BLUE,.27*strength)
            batch(pairs(coords[mask]),6.1,ICE,.98*strength)
            batch(pairs(coords[mask]),3.8,W,strength)
            for x,y in coords[mask&lead]:
                if -60<x<1980 and -60<y<1140:
                    glow(x,y,40,BLUE,.64*strength)
                    dot(x,y,5.4,W,strength)
        pulse(q,selected,a)
        # On the main beat the front hits the model. Keep a finer current between waves.
        if t<JOIN:
            front=along(f)
            tail=along(np.maximum(0,f-.092))
            lines(np.stack((tail,front),axis=1)[lead],2.65,ICE,.88*a)
            batch(pairs(front[lead]),7.4,ICE,a)
        else:
            p=((beat+freq*41.1)%6)/6
            pts=along(p[:,None])
            lines(np.stack((along(np.maximum(0,p[:,None]-.036)),pts),axis=1)[~selected],1.9,BLUE,.81)
            batch(pairs(pts[~selected]),4.6,ICE,.96)
            glow(*self.center,270,BLUE,.35*exp(-4*(beat%1)))
    def legend(self):
        if self.t<JOIN:
            caption('训练数据示例','从书籍、网页和代码中提取文本',1-e(84.68,85.4,self.t))
        else:
            a=e(87.24,87.72,self.t)*(1-e(89.88,90.54,self.t))
            text('把文本切成 token，分批送入模型',960,944,42,W,495,a)
    def draw(self):
        t=self.t
        x,y=self.center
        sky(t,x,y,self.amp,self)
        model(t,x,y,self.size,self.low,self.amp,1)
        if t>=JOIN:
            flash(x,y,.62*attack(t,87,9),1.31)

def frame(t):
    n=round(t*60)
    t=n/60
    if n<56*60:return prior.frame(t)
    if 58.2<=t<85:return old.frame(t) if t<FAR else before(t)
    surface=sk.Surface(1920,1080)
    g.cv=surface.getCanvas()
    g.cv.clear(color(BG))
    low,amp=envelope()[n]
    if t<58.2:
        # No repeated frames. The expanded first checkpoint still joins STEP 10 at 58.20.
        x=(t-56)/2.20
        local=57+1.2*x-.28*x*(1-x)
        low,amp=envelope()[round(local*60)]
        background(local,0,amp)
        model(local,960,436,149,low,amp,0)
        writing(local)
        glow(960,436,445,BLUE,.32*attack(t,56.13,5))
    elif n<FRAMES[0]:
        background(t,1,amp)
        Inflow(t,low,amp).draw()
    else:
        i=max(j for j,n0 in enumerate(FRAMES) if n>=n0)
        duration=FRAMES[i+1]-FRAMES[i]
        q=(n-FRAMES[i])/duration
        # Show the answer to the prediction on the hit at 94.68, then carry its
        # gradient to the input on 98.52 without moving the underlying music.
        if i==0:s=.36+3.48*q
        elif i==1:s=float(np.interp(q,[0,1/3,1],[0,1.44,3.84]))
        elif i==2:s=float(np.interp(q,[0,2/3,1],[0,3.10,3.84]))
        else:s=3.84*q
        background(t,1,amp)
        sequence(i,s,low,amp,t)
    return np.asarray(surface.makeImageSnapshot())
from astra_training_v2 import frame as before
