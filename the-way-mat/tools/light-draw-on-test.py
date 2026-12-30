# light draws itself on: path from the bottom, hill, crosses, rays. off frame + on frame, locked camera
import sys,numpy as np; from PIL import Image,ImageFilter; from multiprocessing import Pool
W,H=1080,1920; K=1080/230
def ld(i): return np.asarray(Image.open(f'v5/f/{i:03d}.png').convert('RGB'),np.float32)/255
yy,xx=np.mgrid[0:H,0:W].astype(np.float32); x=xx/K; y=yy/K
r=np.hypot(x-124,y-165); T=np.full((H,W),1.,np.float32)
hill=(y>170)&(y<204)&((x<94)|(x>156)); path=(y>=176)&~hill; ray=(y<176)&(r>=45); cr=(y<176)&(r<45)&~hill
T[path]=(.55*np.clip((316-y)/140,0,1))[path]; T[hill]=(.55+.12*np.clip(np.abs(x-124)/78,0,1))[hill]
T[cr]=(.62+.18*np.clip((178-y)/55,0,1))[cr]; T[ray]=(.82+.18*np.clip((r-45)/45,0,1))[ray]
mat=(x>22)&(x<222)&(y>72)&(y<332)
G=np.clip(1.15-np.hypot((x-125)/150,(y-215)/210)**2*.75,.12,1)[...,None]  # phone flash falloff
C,D,E=22,30,96   # click frame, draw length, total
def one(n):
    a=ld(40) if n>=8 else ld(33+n); b=ld(66)
    p=np.clip((n-C)/D,0,1); q=p*1.08
    m=np.where(mat,np.clip((q-T)/.05,0,1),p**2)[...,None]; edge=(np.where(mat&(q>T),np.exp(-((q-T)/.05)**2),0)*(0<p<1))[...,None]
    base=(a**1.25)*.62*G; lit=np.clip(b-a,0,1)*np.array([1.15,1.0,.8],np.float32)
    f=base+m*lit*(1+.7*edge)+m*(b**2.2)*.25*G
    im=Image.fromarray((np.clip(f,0,1)*255).astype('u1'))
    bl=np.asarray(im.resize((270,480)).filter(ImageFilter.GaussianBlur(7)).resize((W,H),Image.BILINEAR),np.float32)/255
    hi=np.clip(f-.45,0,1); im=Image.fromarray((np.clip(np.clip(f,0,1)+m*bl*.28,0,1)*255).astype('u1'))
    t=n/24; z=1.03+.10*(n/E)**1.5; w,h=W/z,H/z; cx=W/2+5*np.sin(t*2.1)+2*np.sin(t*5.3); cy=H*.485+6*np.sin(t*1.7+1)+2*np.cos(t*4.7)
    l=np.clip(cx-w/2,0,W-w); u=np.clip(cy-h/2,0,H-h)
    im.transform((W,H),Image.EXTENT,(l,u,l+w,u+h),Image.BICUBIC).save(f'v5/o/{n:03d}.png',compress_level=1)
if __name__=='__main__':
    with Pool(4) as P: P.map(one,range(E))
