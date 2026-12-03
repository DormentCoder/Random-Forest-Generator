import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate, cross_val_predict, GroupKFold, TimeSeriesSplit)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (balanced_accuracy_score, roc_auc_score, confusion_matrix, classification_report, brier_score_loss, average_precision_score)
from sklearn.base import clone
from sklearn.datasets import make_moons
from matplotlib.colors import ListedColormap
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.calibration import calibration_curve
from scipy.stats import binomtest

rng = np.random.default_rng(42)
ids = np.arange(5)
sample = rng.choice(ids, size=5, replace=True)
excluded = ids[~np.isin(ids, sample)]
rate = np.mean([np.isin(0, rng.choice(ids, size=5, replace=True)) for _ in range(2000)])
print(sample, excluded, rate)
assert len(sample) == 5 and not np.intersect1d(sample, excluded).size
assert abs(rate - (1-(4/5)**5)) < 0.05
probs = np.array([.51,.55,.05,.10,.52])
hard = probs > 0.5
vote = np.argmax(np.bincount(np.where(hard, 1, 0)))
soft = np.mean(probs > 0.5)
print(vote, probs.mean(), soft)
assert vote == 1 and soft == 0.6
data = load_breast_cancer(as_frame=True)
X = data.data
y = data.target
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(X_dev.shape, X_test.shape)
assert X_dev.shape == (426,30) and X_test.shape == (143,30)
assert not set(X_dev.index) & set(X_test.index)
assert y.nunique() == 2
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def pipe(est): return Pipeline([('impute', SimpleImputer(strategy='median')), ('model', est)])
baselines = {'Dummy':pipe(DummyClassifier(strategy='most_frequent')), 'Tree':pipe(DecisionTreeClassifier(random_state=42)), 'Forest':pipe(RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1))}
rows=[]
for name, est in baselines.items():
    scores = cross_validate(est, X_dev, y_dev, cv=cv, scoring='balanced_accuracy')['test_score']
    rows.append([name, np.mean(scores), np.std(scores)])
baseline_table=pd.DataFrame(rows,columns=['model','mean','sd'])
print(baseline_table)
assert len(baseline_table) == 3 and baseline_table["mean"].between(0,1).all()
oob = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42, n_jobs=1)
oob.fit(X_dev, y_dev)
op = oob.oob_decision_function_
valid = op.sum(axis=1)>0
oob_bal = balanced_accuracy_score(y_dev[valid], np.argmax(op[valid], axis=1))
print(oob.oob_score_,oob_bal,valid.sum())
assert op.shape == (426,2) and 0 <= oob_bal <= 1
space={'model__n_estimators':[100,200], 'model__max_features':['sqrt',.5], 'model__max_depth':[4,8,None], 'model__min_samples_leaf':[1,3,8]}

def make_search(splitter, X, y):
    return RandomizedSearchCV(pipe(RandomForestClassifier(random_state=42,n_jobs=1)),space,n_iter=20,cv=splitter,scoring='balanced_accuracy',random_state=42,n_jobs=1,refit=True)
search=make_search(cv, X_dev, y_dev)
search.fit(X_dev, y_dev)
print(search.best_params_, search.best_score_)
assert len(search.cv_results_["params"]) == 20 and 0 <= search.best_score_ <= 1
ranking = pd.DataFrame(search.cv_results_).sort_values('rank_test_score')
print(ranking[['rank_test_score','mean_test_score','std_test_score','mean_fit_time','params']].head(5).to_string(index=False))
assert ranking.iloc[0].rank_test_score == 1

outer = StratifiedKFold(n_splits=3, shuffle=True, random_state=7)
inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=11)
tree_space = {'model__max_depth':[2,4,8,None], 'model__min_samples_leaf':[1,3,8], 'model__criterion':['gini','entropy']}

def make_tree_search(splitter):
    return RandomizedSearchCV(pipe(DecisionTreeClassifier(random_state=42)), tree_space,
        n_iter=8, cv=splitter, scoring='balanced_accuracy', random_state=42, n_jobs=1, refit=True)
outer_rows=[]
for fold,(tr,va) in enumerate(outer.split(X_dev,y_dev),1):
    a,b=X_dev.iloc[tr], X_dev.iloc[va]
    c,d=y_dev.iloc[tr], y_dev.iloc[va]
    sr = make_search(inner, a, c)
    sr.fit(a, c)
    tree = make_tree_search(inner)
    tree.fit(a, c)
    fr = balanced_accuracy_score(d, sr.best_estimator_.predict(b))
    dt = balanced_accuracy_score(d, tree.best_estimator_.predict(b))
    outer_rows.append([fold, dt, fr, fr - dt])
nested=pd.DataFrame(outer_rows,columns=['fold','tree','forest','difference'])
print(nested.round(3))
print(nested[['tree','forest','difference']].mean().round(3))
assert len(nested) == 3 and np.allclose(nested.forest-nested.tree,nested.difference)
def gap_train_test_split(data, gap=1, n_splits=3):
    values = np.asarray(data)
    if values.ndim == 1:
        return GroupKFold(n_splits=n_splits).split(np.zeros((len(values), 1)), groups=values)
    return TimeSeriesSplit(n_splits=n_splits, gap=gap).split(values)
groups=np.repeat(np.arange(12),2)
demo=np.arange(24).reshape(-1,1)
group_splits = list(gap_train_test_split(groups, gap=1, n_splits=3))
for tr,va in group_splits:
    assert not np.intersect1d(groups[tr], groups[va]).size
time_splits = list(gap_train_test_split(demo, gap=1, n_splits=3))
for tr,va in time_splits:
    assert tr.max() + 1 < va.min()
    print(tr.min(),tr.max(),va.min(),va.max())
assert len(group_splits) == 3
assert len(time_splits) == 3
Xm,ym=make_moons(n_samples=400,noise=.28,random_state=42)
ma,mb,mc,md=train_test_split(Xm,ym,test_size=.30,stratify=ym,random_state=42)
models={'Depth 3':DecisionTreeClassifier(max_depth=3,random_state=42),'Unrestricted':DecisionTreeClassifier(random_state=42),'Forest':RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1)}
xx,yy=np.meshgrid(np.linspace(Xm[:,0].min()-.3,Xm[:,0].max()+.3,180),np.linspace(Xm[:,1].min()-.3,Xm[:,1].max()+.3,180))
grid=np.c_[xx.ravel(),yy.ravel()]
fig,axes=plt.subplots(1,3,figsize=(12,3.5),sharex=True,sharey=True)
for ax,(name,est) in zip(axes,models.items()):
    est.fit(ma,mb)
    z=est.predict(grid).reshape(xx.shape)
    ax.contourf(xx,yy,z,levels=[-.5,.5,1.5],cmap=ListedColormap(['#cde7fa','#f8dbb7']))
    ax.scatter(mb[:,0],mb[:,1],c=md,cmap=ListedColormap(['#1261a0','#bb6218']),s=15,edgecolors='white',linewidths=.25, marker='o')
    score = balanced_accuracy_score(md, est.predict(mb))
    ax.set_title(f'{name} ({score:.2f})')
    ax.set_xlabel('Feature 1')
axes[0].set_ylabel('Feature 2'); fig.tight_layout(); plt.show()
assert grid.shape[1]==2 and len(models)==3
sensitivity_search=GridSearchCV(pipe(RandomForestClassifier(n_estimators=80,random_state=42,n_jobs=1)),{'model__max_depth':[2,4,8,None],'model__min_samples_leaf':[1,5,15]},cv=cv,scoring='balanced_accuracy',n_jobs=1,refit=False)
sensitivity_search.fit(ma,mc)
hm=pd.DataFrame(sensitivity_search.cv_results_)
hm['depth']=hm.param_model__max_depth.map(lambda v: 'None' if v is None else str(v))
heat= hm.pivot(index='depth', columns='param_model__min_samples_leaf', values='mean_test_score')
print(heat.round(3))
fig,ax=plt.subplots(figsize=(6,3.5)); im=ax.imshow(heat.values,cmap='Blues',aspect='auto',vmin=.8,vmax=1)
ax.set_xticks(range(4), labels=heat.columns); ax.set_yticks(range(3), labels=heat.index); ax.set_xlabel('Maximum depth'); ax.set_ylabel('Minimum leaf size')
for i in range(3):
    for j in range(4): ax.text(j,i,f'{heat.iloc[i,j]:.3f}',ha='center',va='center',color='white' if heat.iloc[i,j]>.91 else 'black')
fig.colorbar(im,ax=ax,label='Mean balanced accuracy'); fig.tight_layout(); plt.show()
assert heat.shape==(3,4) and np.isfinite(heat.values).all()
rng_leak=np.random.default_rng(123)
g=np.repeat(np.arange(100),8)
labels=np.tile([0,1],50); rng_leak.shuffle(labels)
fingerprints=rng_leak.normal(size=(100,8))
X_leak=fingerprints[g]+rng_leak.normal(scale=.015,size=(800,8))
y_leak=labels[g]
row_cv=StratifiedKFold(5,shuffle=True,random_state=42)
group_cv=StratifiedGroupKFold(5,shuffle=True,random_state=42)
leak_model=RandomForestClassifier(n_estimators=80,random_state=42,n_jobs=1)
row_scores=cross_val_score(leak_model, X_leak, y_leak, cv=row_cv, scoring='balanced_accuracy')
group_scores=cross_val_score(leak_model, X_leak, y_leak, cv=group_cv, scoring='balanced_accuracy')
assert all(not set(g[tr]) & set(g[va]) for tr,va in group_cv.split(X_leak,y_leak,g))
print('Row-wise',row_scores.round(3),'mean',row_scores.mean().round(3))
print('Group-wise',group_scores.round(3),'mean',group_scores.mean().round(3))
assert len(row_scores)==len(group_scores)==5
ablation_models={'Single tree':DecisionTreeClassifier(random_state=42),'Full data, all features':RandomForestClassifier(n_estimators=80,bootstrap=False,max_features=None,random_state=42,n_jobs=1),'Bagged, all features':RandomForestClassifier(n_estimators=80,bootstrap=True,max_features=None,random_state=42,n_jobs=1),'Full data, random features':RandomForestClassifier(n_estimators=80,bootstrap=False,max_features='sqrt',random_state=42,n_jobs=1),'Random forest':RandomForestClassifier(n_estimators=80,bootstrap=True,max_features='sqrt',random_state=42,n_jobs=1)}
abl=pd.DataFrame({name: cross_val_score(est, X_leak, y_leak, cv=row_cv, scoring='balanced_accuracy') for name,est in ablation_models.items()})
print(abl.mean().round(3)); print(abl.std(ddof=1).round(3))
assert abl.shape==(5,5)
repeated=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=19)
repeat_scores=pd.DataFrame({name:... for name,est in [('Tree',baselines['Tree']),('Forest',baselines['Forest'])]})
print(repeat_scores.agg(['mean','std']).round(3))
size_rows=[]
for b in [10,30,80,150]:
    est=pipe(RandomForestClassifier(n_estimators=b,random_state=42,n_jobs=1))
    res=cross_validate(est, X_leak, y_leak, cv=row_cv, scoring='balanced_accuracy', return_estimator=False)
    size_rows.append([b,res['test_score'].mean(),res['fit_time'].mean()])
size_table=pd.DataFrame(size_rows,columns=['trees','mean','fit_seconds'])
print(size_table.round(3))
assert repeat_scores.shape==(15,2) and len(size_table)==4
oof = cross_val_predict(search.best_estimator_, X_dev, y_dev, cv=cv, method='predict_proba')[:, 1]
threshold_rows=[]
for t in np.linspace(0,1,101):
    tn,fp,fn,tp=confusion_matrix(y_dev,oof>=t,labels=[0,1]).ravel()
    threshold_rows.append([t,tp/(tp+fn),tn/(tn+fp)])
thresholds=pd.DataFrame(threshold_rows,columns=['threshold','sensitivity','specificity'])
eligible = thresholds[thresholds.sensitivity >= .95].sort_values(['specificity','threshold'],ascending=False)
threshold=float(eligible.iloc[0].threshold)
print(eligible.head(1))
assert 0<=threshold<=1 and eligible.iloc[0].sensitivity>=.95
final_model=search.best_estimator_
locked_tree=make_tree_search(cv).fit(X_dev,y_dev)
p_test = locked_tree.predict_proba(X_test)[:, 1]
y_hat = (p_test >= threshold).astype(int) 
print(confusion_matrix(y_test,y_hat,labels=[0,1]))
print(classification_report(y_test,y_hat,target_names=['benign','malignant'],zero_division=0))
rng=np.random.default_rng(25)
actual=y_test.to_numpy()
neg=np.flatnonzero(actual==0)
pos=np.flatnonzero(actual==1)
boot=[]
for _ in range(1000):
    ix = np.concatenate([rng.choice(neg, size=len(neg), replace=True), rng.choice(pos, size=len(pos), replace=True)])
    boot.append(balanced_accuracy_score(actual[ix], locked_tree.predict(X_test.iloc[ix])))
interval = np.percentile(boot, [2.5, 97.5])
print(interval)
obs,pred=calibration_curve(actual,p_test,n_bins=5,strategy='quantile')
plt.plot(pred,obs,'o-')
plt.plot([0,1],[0,1],'--')
plt.xlabel('Mean predicted probability')
plt.ylabel('Observed malignant fraction')
plt.show()
assert len(boot)==1000 and interval[0]<=interval[1]
a_pred=locked_tree.predict(X_test)
b_pred=final_model.predict(X_test)
y_true=y_test.to_numpy()
a_ok=a_pred==y_true; b_ok=b_pred==y_true
n01=int((~a_ok & b_ok).sum()); n10=int((a_ok & ~b_ok).sum())
point= paired_differences = b_pred != a_pred
rng_pair=np.random.default_rng(101); diffs=[]
for _ in range(1000):
    ix=np.r_[rng_pair.choice(neg,len(neg),replace=True),rng_pair.choice(pos,len(pos),replace=True)]
    diffs.append(balanced_accuracy_score(y_true[ix],b_pred[ix])-balanced_accuracy_score(y_true[ix],a_pred[ix]))
print('Paired balanced accuracy difference',round(point,3),'conditional interval',np.quantile(diffs,[.025,.975]).round(3))
print('Discordant cases',n01,n10,'McNemar exact p',binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.)
assert len(diffs)==1000 and n01+n10<=len(y_test)