import pickle, json, time, warnings, numpy as np, scipy.sparse as sp
warnings.filterwarnings('ignore')
import opt
from opt import *
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
df=d['df']; X=d['X']; classes=d['classes']
Fall=np.hstack([Z,C]); y=yd[te]
def met(p,y=y):
    return dict(acc=accuracy_score(y,p),prec=precision_score(y,p,average='macro',zero_division=0),rec=recall_score(y,p,average='macro',zero_division=0),
      f1=f1_score(y,p,average='macro'),wf1=f1_score(y,p,average='weighted'),mcc=matthews_corrcoef(y,p))
out={}; preds={}
def go(name,mk,Ftr,Fte):
    t=time.time(); m=mk().fit(Ftr[tr],yd[tr]); tt=time.time()-t
    t=time.time(); p=m.predict(Fte[te]); inf=(time.time()-t)/len(te)*1000
    r=met(p); r['train_s']=tt; r['inf_ms']=inf; out[name]=r; preds[name]=p; print(name,r,flush=True)
go('Logistic Regression',lambda:LogisticRegression(max_iter=300,C=1),Fall,Fall)
go('Linear SVM (SVD+ctx)',lambda:LinearSVC(C=0.5),Fall,Fall)
go('k-NN (k=5)',lambda:KNeighborsClassifier(5,metric='cosine'),Fall,Fall)
go('Random Forest (200)',lambda:RandomForestClassifier(200,n_jobs=1,random_state=0),Fall,Fall)
go('Complement NB (TF-IDF)',lambda:ComplementNB(alpha=0.3),X,X)
go('Linear SVM (TF-IDF)',lambda:LinearSVC(C=0.5),X,X)
go('MLP default (128-64)',lambda:MLPClassifier((128,64),max_iter=60,random_state=0),Fall,Fall)
# proposed: best QDCARO config over seeds
R=json.load(open('opt_results_main.json'))
q=[r for r in R if r['name']=='QDCARO']; bq=min(q,key=lambda r:r['gbf'])
x=np.array(bq['gb']); mk=np.array(bq['gbm'])
clf,F,(h1,h2,a,lr,m)=fitness(x,mk,full=True)
t=time.time(); p=clf.predict(F[te]); inf=(time.time()-t)/len(te)*1000
r=met(p); r['inf_ms']=inf; r['params']=int(sum(w.size for w in clf.coefs_)+sum(b.size for b in clf.intercepts_)); out['QDCARO-MLP (proposed)']=r; preds['QDCARO-MLP (proposed)']=p
print('proposed',r)
# McNemar vs each baseline
from scipy.stats import chi2
def mcnemar(p1,p2):
    c1=(p1==y); c2=(p2==y); b=int((c1&~c2).sum()); c=int((~c1&c2).sum())
    if b+c==0: return 1.0,b,c
    s=(abs(b-c)-1)**2/(b+c); return float(1-chi2.cdf(s,1)),b,c
mc={k:mcnemar(preds['QDCARO-MLP (proposed)'],v) for k,v in preds.items() if k!='QDCARO-MLP (proposed)'}
# per-crop accuracy of the proposed model on disease task
cropte=df.crop.values[te]; percrop={}
for c in sorted(set(cropte)):
    ix=cropte==c; percrop[c]=dict(n=int(ix.sum()),acc=float(accuracy_score(y[ix],p[ix])),f1=float(f1_score(y[ix],p[ix],average='macro')))
# other task heads with the optimised architecture
tasks={}
for tn,col in [('Crop (11 classes)','crop'),('Severity (4)','sev'),('Pathogen group (4)','disease_type')]:
    le=LabelEncoder().fit(df[col].str.strip()); yy=le.transform(df[col].str.strip())
    c2=MLPClassifier((h1,h2),alpha=a,learning_rate_init=lr,max_iter=60,random_state=0).fit(F[tr],yy[tr]); pp=c2.predict(F[te])
    c3=MLPClassifier((128,64),max_iter=60,random_state=0).fit(Fall[tr],yy[tr]); p3=c3.predict(Fall[te])
    tasks[tn]=dict(opt=met(pp,yy[te]),default=met(p3,yy[te]),k=len(le.classes_))
    if col=='sev': sev_pred=pp; sev_le=le
    print(tn,tasks[tn],flush=True)
# recommendation
remedy=df.remedy_en.astype(str).values
tv=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),min_df=2,sublinear_tf=True).fit(remedy[tr]); Rm=tv.transform(remedy)
Xte=X[te]; S=cosine_similarity(Xte,X[tr]); trd=yd[tr]; trs_=df.sev.str.strip().values[tr]
def rec(mode):
    h1_=h3_=h5_=0; cs=[]; 
    for qi,i in enumerate(te):
        s=S[qi].copy()
        if mode=='pred': s[trd!=p[qi]]=-1
        elif mode=='pred+sev':
            s2=s.copy(); s2[trd!=p[qi]]=-1; s2[trs_!=sev_le.classes_[sev_pred[qi]]]-=0.5; s=s2
        elif mode=='oracle': s[trd!=yd[i]]=-1
        order=np.argsort(-s)[:40]; seen=[]; 
        for o in order:
            rr=remedy[tr[o]]
            if rr not in seen: seen.append(rr)
            if len(seen)==5: break
        truth=remedy[i]
        h1_+=truth in seen[:1]; h3_+=truth in seen[:3]; h5_+=truth in seen[:5]
        cs.append(float(cosine_similarity(tv.transform([seen[0]]),Rm[i])[0,0]))
    n=len(te); return dict(hit1=h1_/n,hit3=h3_/n,hit5=h5_/n,sim=float(np.mean(cs)))
recs={m_:rec(m_) for m_ in ['global','pred','pred+sev','oracle']}
print(recs)
json.dump(dict(base=out,mc=mc,percrop=percrop,tasks=tasks,recs=recs,best=dict(h1=h1,h2=h2,alpha=a,lr=lr,nblocks=int(m.sum()),seed=bq['seed'],nfeat=int(m.sum()*BS+C.shape[1]))),open('baseline_results.json','w'),indent=1,default=float)
np.save('proposed_pred.npy',p)
