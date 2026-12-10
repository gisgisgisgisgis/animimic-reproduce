# legs coloured by joint chain: near = blue/cyan, far = red/orange; video crop on top; prints foot x per frame
import sys,json,torch,numpy as np; sys.path[:0]=[".","scripts/davis"]
from PIL import Image,ImageDraw
from animamimic.sequence import load_sequence
from animamimic.render import RasterRenderer,render_in_chunks
from far_legs import dominant_joint
d=torch.device("cuda"); sq,out=sys.argv[1],sys.argv[2]; q=load_sequence(sq,d,384,0); c=json.load(open(sq+"/davis_crop.json")); fr=[2,8,12,16,20,24,30]
L={"nearF":([8,9,10,11],(40,90,255)),"farF":([13,14,15,16],(255,120,0)),"nearH":([18,19,20,21],(0,190,220)),"farH":([23,24,25,26],(230,0,60))}
dom=dominant_joint(q.rig); F=q.mesh.faces; box=(90,150,345,290); z=2
def up(a): return np.asarray(Image.fromarray(a).crop(box).resize(((box[2]-box[0])*z,(box[3]-box[1])*z)))
row=[]
for t in fr:
    raw=Image.open(f"/home/kai1115/code/davis/DAVIS/JPEGImages/480p/{c['name']}/{c['davis_frames'][t]:05d}.jpg").convert("RGB"); im=Image.new("RGB",(c["side"],)*2); im.paste(raw,(-c["crop_left"],-c["crop_top"])); a=up(np.asarray(im.resize((384,384)))).copy(); im=Image.fromarray(a); ImageDraw.Draw(im).text((6,6),str(t),fill="yellow"); row.append(np.asarray(im))
rows=[np.concatenate(row,1)]
for p in sys.argv[3:]:
    V=torch.from_numpy(np.load(p)["verts"]).to(d); xy,dep=q.camera.project(V)
    n=384; row=[]
    for t in fr:
        # dense point z-buffer from face samples
        w=torch.rand(len(F),12,3,device=d); w=w/w.sum(-1,keepdim=True)
        P=(w[...,None]*V[t][F][:,None]).sum(2).reshape(-1,3); x,zz=q.camera.project(P[None]); x,zz=x[0],zz[0].reshape(-1)
        col=torch.full((q.mesh.verts.shape[0],3),170.,device=d)
        for js,cc in L.values(): col[torch.isin(dom,torch.tensor(js,device=d))]=torch.tensor(cc,dtype=torch.float32,device=d)
        C=col[F[:,0]][:,None].expand(-1,12,3).reshape(-1,3)
        o=zz.argsort(descending=True); i=x[o].long().clamp(0,n-1); im=np.full((n,n,3),255,np.uint8); i=i.cpu().numpy(); im[i[:,1],i[:,0]]=C[o].cpu().numpy().astype(np.uint8)
        g=q.mask[t].cpu().numpy()>.5; e=g^(np.roll(g,1,0)&np.roll(g,-1,0)&np.roll(g,1,1)&np.roll(g,-1,1)&g); im[e]=0
        row.append(up(im))
    rows.append(np.concatenate(row,1))
    f=lambda k,t:float(xy[t,torch.isin(dom,torch.tensor(L[k][0][-2:],device=d)),0].mean())
    print(p); 
    for a,b in (("farF","nearF"),("farH","nearH")): print(" ",a,"-",b,"x (negative = ahead):",[round(f(a,t)-f(b,t)) for t in range(len(V))])
Image.fromarray(np.concatenate(rows)).save(out)
