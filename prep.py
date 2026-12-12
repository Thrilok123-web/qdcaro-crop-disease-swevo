import pandas as pd, numpy as np, pickle, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import scipy.sparse as sp
t0=time.time()
df=pd.read_csv('/mnt/user-data/uploads/crop_disease_remediation.csv')
df['crop']=df.crop_name_en.str.lower().str.strip()
df['disease']=df.crop+' | '+df.disease_name_en.str.strip()
df['sev']=df.severity_level.str.strip()
df['text']=df.question_en.astype(str)+' || '+df.question_hi.astype(str)+' || '+df.question_mr.astype(str)
groups=df.question_en.factorize()[0]
y=LabelEncoder().fit(df.disease); yd=y.transform(df.disease)
# 70/15/15 group-stratified split
sgk=StratifiedGroupKFold(n_splits=20,shuffle=True,random_state=42)
folds=[te for _,te in sgk.split(df,yd,groups)]
test=np.concatenate(folds[:3]); val=np.concatenate(folds[3:6]); train=np.concatenate(folds[6:])
print(len(train),len(val),len(test))
assert not set(groups[train])&set(groups[test]) and not set(groups[train])&set(groups[val])
tf=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),min_df=3,sublinear_tf=True,max_features=60000)
Xtr=tf.fit_transform(df.text.iloc[train]); X=tf.transform(df.text)
print('tfidf',X.shape,time.time()-t0)
svd=TruncatedSVD(192,random_state=42).fit(Xtr)
Z=svd.transform(X); print('svd',time.time()-t0, svd.explained_variance_ratio_.sum())
Z=Z/ (Z[train].std(0)+1e-9)
ctx=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(df[['season','indian_state(major)']].iloc[train])
C=ctx.transform(df[['season','indian_state(major)']])
pickle.dump(dict(df=df,Z=Z,C=C,X=X,yd=yd,groups=groups,train=train,val=val,test=test,classes=y.classes_,svdvar=float(svd.explained_variance_ratio_.sum())),open('data.pkl','wb'))
