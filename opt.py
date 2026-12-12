import pickle, time, json, sys, warnings, numpy as np
warnings.filterwarnings('ignore')
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, matthews_corrcoef
d=pickle.load(open('data.pkl','rb'))
Z,C,yd,tr,va,te=d['Z'],d['C'],d['yd'],d['train'],d['val'],d['test']
NB=24; BS=8; DIM=4+NB; LAM=0.02
rng_sub=np.random.RandomState(7); trs=rng_sub.choice(tr,int(0.5*len(tr)),replace=False)
def decode(x,mask=None):
    h1=int(round(32+x[0]*224)); h2=int(round(16+x[1]*112)); a=10**(-6+4*x[2]); lr=10**(-3.5+1.5*x[3])
    m=(x[4:]>0.5) if mask is None else mask.astype(bool)
    if m.sum()==0: m=m.copy(); m[int(np.argmax(x[4:]))]=True
    return h1,h2,a,lr,m
def feats(m):
    idx=np.concatenate([np.arange(b*BS,(b+1)*BS) for b in range(NB) if m[b]])
    return np.hstack([Z[:,idx],C])
cache={}
def fitness(x,mask=None,full=False):
    h1,h2,a,lr,m=decode(x,mask)
    key=(h1,h2,round(np.log10(a),2),round(np.log10(lr),2),tuple(m),full)
    if key in cache and not full: return cache[key]
    F=feats(m); idt=tr if full else trs
    clf=MLPClassifier((h1,h2),alpha=a,learning_rate_init=lr,max_iter=60 if full else 15,random_state=0).fit(F[idt],yd[idt])
    if full: return clf,F,(h1,h2,a,lr,m)
    f=1-f1_score(yd[va],clf.predict(F[va]),average='macro')+LAM*m.sum()/NB
    cache[key]=f; return f

class Chaos:
    def __init__(s,seed): s.z=0.1+0.8*np.random.RandomState(seed).rand()
    def r(s,n=None):
        if n is None:
            s.z=4*s.z*(1-s.z); s.z=min(max(s.z,1e-6),1-1e-6); return s.z
        return np.array([s.r() for _ in range(n)])

def run(name,seed,NP=8,T=8):
    rs=np.random.RandomState(seed); ch=Chaos(seed+100)
    chaos=name in('CARO','QDCARO'); quant=name in('QARO','QDCARO')
    R=(lambda n=None: ch.r(n)) if chaos else (lambda n=None: rs.rand() if n is None else rs.rand(n))
    X=np.array([R(DIM) for _ in range(NP)]) if chaos else rs.rand(NP,DIM)
    th=rs.rand(NP,NB)*np.pi/2 if quant else None
    def obs(i): return rs.rand(NB)<np.sin(th[i])**2
    def ev(i,x,mk=None): return fitness(x,mk)
    masks=[obs(i) for i in range(NP)] if quant else [None]*NP
    fit=np.array([ev(i,X[i],masks[i]) for i in range(NP)])
    best=int(np.argmin(fit)); gb=X[best].copy(); gbf=fit[best]; gbm=None if masks[best] is None else masks[best].copy()
    hist=[gbf]; nev=NP; t0=time.time()
    V=np.zeros((NP,DIM)); pb=X.copy(); pbf=fit.copy()
    alpha_g=X[np.argsort(fit)[:3]].copy()
    for t in range(1,T+1):
        order=np.argsort(fit)
        if name=='PSO':
            for i in range(NP):
                w=0.9-0.5*t/T
                V[i]=w*V[i]+1.5*rs.rand(DIM)*(pb[i]-X[i])+1.5*rs.rand(DIM)*(gb-X[i]); X[i]=np.clip(X[i]+V[i],0,1)
                f=fitness(X[i]); nev+=1
                if f<pbf[i]: pbf[i]=f; pb[i]=X[i].copy()
                fit[i]=f
                if f<gbf: gbf=f; gb=X[i].copy()
        elif name=='GWO':
            a=2*(1-t/T); lead=X[order[:3]].copy()
            for i in range(NP):
                nx=np.zeros(DIM)
                for L in lead:
                    A=2*a*rs.rand(DIM)-a; Cc=2*rs.rand(DIM); nx+=(L-A*np.abs(Cc*L-X[i]))/3
                X[i]=np.clip(nx,0,1); fit[i]=fitness(X[i]); nev+=1
                if fit[i]<gbf: gbf=fit[i]; gb=X[i].copy()
        elif name=='WOA':
            a=2*(1-t/T)
            for i in range(NP):
                p=rs.rand(); A=2*a*rs.rand()-a; Cc=2*rs.rand()
                if p<0.5:
                    if abs(A)<1: nx=gb-A*np.abs(Cc*gb-X[i])
                    else: xr=X[rs.randint(NP)]; nx=xr-A*np.abs(Cc*xr-X[i])
                else:
                    l=rs.uniform(-1,1); nx=np.abs(gb-X[i])*np.exp(l)*np.cos(2*np.pi*l)+gb
                X[i]=np.clip(nx,0,1); fit[i]=fitness(X[i]); nev+=1
                if fit[i]<gbf: gbf=fit[i]; gb=X[i].copy()
        elif name=='RS':
            for i in range(NP):
                X[i]=rs.rand(DIM); fit[i]=fitness(X[i]); nev+=1
                if fit[i]<gbf: gbf=fit[i]; gb=X[i].copy()
        else: # ARO family
            Xn=X.copy(); fn=fit.copy(); mn=list(masks)
            for i in range(NP):
                r=R(); A=4*(1-t/T)*np.log(1/max(r,1e-6))
                if quant: Dq=rs.randint(1,NP)
                j=rs.choice([k for k in range(NP) if k!=i])
                Lh=(np.e-np.exp(((t-1)/T)**2))*np.sin(2*np.pi*R()); c=np.zeros(DIM); c[rs.permutation(DIM)[:max(1,int(np.ceil(R()*DIM)))]]=1; Rv=Lh*c
                if A>1:
                    v=X[j]+Rv*(X[i]-X[j])+np.round(0.5*(0.05+R()))*rs.randn()
                else:
                    H=((T-t+1)/T)*R(); g=np.zeros(DIM); g[min(DIM-1,int(np.ceil(DIM*R()))-1)]=1
                    b=X[i]+H*g*X[i]; v=X[i]+Rv*(R()*b-X[i])
                if quant:  # delta-potential-well tunnelling around elite attractor
                    pq=0.6*(1-t/T)+0.2
                    if R()<pq:
                        mbest=X[order[:max(2,NP//2)]].mean(0); phi=R(); p=phi*gb+(1-phi)*X[i]
                        beta=1.0-0.5*t/T; u=max(R(),1e-6); sgn=1 if R()<0.5 else -1
                        v=p+sgn*beta*np.abs(mbest-X[i])*np.log(1/u)
                v=np.clip(v,0,1)
                if quant:
                    dth=(0.08*np.pi)*(1-t/T)+0.01*np.pi; bm=gbm if gbm is not None else obs(i); cur=obs(i)
                    th[i]+=np.where(bm&~cur,dth,0)-np.where(~bm&cur,dth,0)
                    mut=np.array([R() for _ in range(NB)])<0.05; th[i][mut]=np.pi/2-th[i][mut]
                    th[i]=np.clip(th[i],0.05,np.pi/2-0.05); mk=obs(i)
                else: mk=None
                f=fitness(v,mk); nev+=1
                if f<fit[i]: Xn[i]=v; fn[i]=f; mn[i]=mk
            X,fit,masks=Xn,fn,mn
            b=int(np.argmin(fit))
            if fit[b]<gbf: gbf=fit[b]; gb=X[b].copy(); gbm=None if masks[b] is None else masks[b].copy()
        if name in('PSO','GWO','WOA','RS'):
            pass
        hist.append(gbf)
    return dict(name=name,seed=seed,hist=[float(h) for h in hist],nev=nev,time=time.time()-t0,gb=gb.tolist(),gbm=None if gbm is None else gbm.tolist(),gbf=float(gbf))

def final_eval(res):
    x=np.array(res['gb']); mk=None if res['gbm'] is None else np.array(res['gbm'])
    clf,F,(h1,h2,a,lr,m)=fitness(x,mk,full=True)
    p=clf.predict(F[te]); y=yd[te]
    res.update(acc=accuracy_score(y,p),prec=precision_score(y,p,average='macro',zero_division=0),rec=recall_score(y,p,average='macro',zero_division=0),
      f1=f1_score(y,p,average='macro'),wf1=f1_score(y,p,average='weighted'),mcc=matthews_corrcoef(y,p),h1=h1,h2=h2,alpha=a,lr=lr,nblocks=int(m.sum()),nfeat=int(m.sum()*BS+C.shape[1]),
      valf1=1-res['gbf']+LAM*m.sum()/NB)
    return res

if __name__=='__main__':
    names=sys.argv[1].split(','); seeds=[int(s) for s in sys.argv[2].split(',')]
    out=[]
    for sd in seeds:
        for n in names:
            cache.clear(); t=time.time(); r=final_eval(run(n,sd)); out.append(r)
            print(n,sd,'f1=%.4f acc=%.4f nb=%d t=%.0fs'%(r['f1'],r['acc'],r['nblocks'],time.time()-t),flush=True)
            json.dump(out,open('opt_results_%s.json'%sys.argv[3],'w'))
