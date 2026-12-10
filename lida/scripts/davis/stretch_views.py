# grey/leg-coloured views of one posed frame from other directions (camera orbit about the vertical axis); red = edges stretched > 30 %
import sys,torch,numpy as np; sys.path[:0]=[".","scripts/davis"]
from PIL import Image
from animamimic.sequence import load_sequence
d=torch.device("cpu"); q=load_sequence(sys.argv[1],d,384,0); V=torch.from_numpy(np.load(sys.argv[2])["verts"]); F=q.mesh.faces; r=q.mesh.verts; rows=[]
L=lambda v:torch.stack([(v[F[:,a]]-v[F[:,b]]).norm(dim=-1) for a,b in((0,1),(1,2),(2,0))],1)
R0=q.camera.R; n=520
for t in (2,16,24,30):
    s=((L(V[t])/L(r).clamp_min(.002))-1).amax(1); ims=[]
    for az,el in ((0,0),(-40,0),(180,0),(140,0),(0,-60)):
        a,e=np.radians(az),np.radians(el); Y=torch.tensor([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]],dtype=torch.float32); X=torch.tensor([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]],dtype=torch.float32)
        P=(V[t]-V[t].mean(0))@Y@R0@X; w=torch.rand(len(F),14,3); w/=w.sum(-1,keepdim=True); p=(w[...,None]*P[F][:,None]).sum(2).reshape(-1,3)
        N=torch.linalg.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); N=N/N.norm(dim=-1,keepdim=True).clamp_min(1e-9); g=60+180*(N@torch.tensor([.3,.5,.8])).abs()
        C=torch.stack([g,g,g],1); C[s>.3]=torch.stack([g,g*.2,g*.2],1)[s>.3]; C=C[:,None].expand(-1,14,3).reshape(-1,3).clamp(0,255)
        o=p[:,2].argsort(descending=True).numpy(); x=(n/2-p[:,0].numpy()*n*.95).astype(int).clip(0,n-1); y=(n/2-p[:,1].numpy()*n*.95).astype(int).clip(0,n-1); im=np.full((n,n,3),255,np.uint8); im[y[o],x[o]]=C.numpy()[o].astype(np.uint8); ims.append(im[90:430])
    rows.append(np.concatenate(ims,1))
Image.fromarray(np.concatenate(rows)).save(sys.argv[3])
