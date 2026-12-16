"""E60: do different models / feature sets make the same mistakes? (train OOF only; test labels are unknown)

    python src/error_overlap.py models     # 7 models: error overlap and error types
    python src/error_overlap.py features   # same LightGBM, different feature sets
    python src/error_overlap.py disagree   # features of wines where only one of full-LGBM / alcohol-only-LGBM is right
    python src/error_overlap.py tree       # full LightGBM vs the alcohol tree, per alcohol bin
    python src/error_overlap.py hybrid     # pick the better of the two per alcohol zone (nested)
Prints to stdout; nothing is written to results/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import *  # noqa: F403,E402  (np, pd, load_data, folds, qwk, ...)

def run_models():
    from sklearn.tree import DecisionTreeRegressor
    tr,_=load_data(); y=tr[TARGET].values; labels=np.arange(3,9)
    names=['lgbm_reg','cat_reg','ebm','rf_clf','clm_steps','ontram_hybrid_steps']
    P={}
    for n in names:
        s=np.load(f'oof/{n}.npz')['oof_score']; t=fit_thresholds_cd(y,s,labels); P[n]=apply_thresholds(s,t,labels)
    # alcohol tree, CV
    s=np.zeros(len(y)); a=tr[['alcohol']].values
    for a_,b_ in folds(y):
        s[b_]=DecisionTreeRegressor(max_depth=3,min_samples_leaf=50,random_state=0).fit(a[a_],y[a_]).predict(a[b_])
    P['alc_tree']=apply_thresholds(s,fit_thresholds_cd(y,s,labels),labels)
    M=list(P)
    print('QWK',{m:round(qwk(y,P[m]),4) for m in M})
    print('acc',{m:round((P[m]==y).mean(),3) for m in M})
    E={m:P[m]!=y for m in M}
    print('\nPairwise: P(B wrong | A wrong)  and Jaccard of error sets')
    print(pd.DataFrame([[ (E[a]&E[b]).sum()/E[a].sum() for b in M] for a in M],index=M,columns=M).round(2))
    print(pd.DataFrame([[ (E[a]&E[b]).sum()/(E[a]|E[b]).sum() for b in M] for a in M],index=M,columns=M).round(2))
    print('\nPairwise: same wrong class | both wrong')
    print(pd.DataFrame([[ ((P[a]==P[b])&E[a]&E[b]).sum()/max((E[a]&E[b]).sum(),1) for b in M] for a in M],index=M,columns=M).round(2))
    nw=sum(E[m].astype(int) for m in M)
    print('\nnumber of models wrong (of %d):'%len(M),np.bincount(nw,minlength=len(M)+1))
    allw=nw==len(M); print('all wrong:',allw.sum(),'of',len(y)); 
    # if independent with each model's rate
    print('expected all-wrong if independent: %.0f'%(len(y)*np.prod([E[m].mean() for m in M])))
    # by true class
    d=pd.DataFrame({'y':y,'nw':nw})
    print('\nby true class: share of wines wrong by >=1 / all models, and mean error rate')
    print(d.groupby('y').agg(n=('nw','size'),err=('nw',lambda x:x.mean()/len(M)),all_wrong=('nw',lambda x:(x==len(M)).mean()),none_wrong=('nw',lambda x:(x==0).mean())).round(3))
    # confusion of consensus errors
    cons=np.round(np.mean([P[m] for m in M],0)).astype(int)
    print('\nAll-wrong wines: true vs mean predicted class')
    print(pd.crosstab(y[allw],cons[allw]))
    print('\nmean of models differing in error cells: share of errors of each model that are 6->5, 5->6, 6->7, 7->6')
    for m in M:
        c=pd.crosstab(y[E[m]],P[m][E[m]]); tot=E[m].sum()
        print(m,{f'{i}->{j}':round(c.loc[i,j]/tot,2) for i,j in [(6,5),(5,6),(6,7),(7,6),(7,8)] if i in c.index and j in c.columns})
    # cost-weighted: squared error
    print('\nsquared-error cost share of all-wrong wines (lgbm_reg):',round((((P['lgbm_reg']-y)**2)[allw].sum()/((P['lgbm_reg']-y)**2).sum()),3))

def run_features():
    import base_models as bm
    from lightgbm import LGBMRegressor
    tr,_=load_data(); y=tr[TARGET].values; labels=np.arange(3,9)
    noA=[f for f in FEATURES if f!='alcohol']
    sets={'all':FEATURES,'alcohol_only':['alcohol'],'no_alcohol':noA,
     'acid_group':['fixed acidity','volatile acidity','citric acid','pH'],
     'so2_sulph_chlor':['free sulfur dioxide','total sulfur dioxide','sulphates','chlorides'],
     'alc+sulphates+vol.acid':['alcohol','sulphates','volatile acidity'],
     'alc+total SO2':['alcohol','total sulfur dioxide']}
    P={}
    for n,fs in sets.items():
        s=np.zeros(len(y))
        for a,b in folds(y):
            s[b]=LGBMRegressor(n_estimators=800,**bm.LGBM_BASE).fit(tr.iloc[a][fs],y[a]).predict(tr.iloc[b][fs])
        P[n]=apply_thresholds(s,fit_thresholds_cd(y,s,labels),labels)
    M=list(P); E={m:P[m]!=y for m in M}
    print('QWK',{m:round(qwk(y,P[m]),4) for m in M})
    print('acc',{m:round((P[m]==y).mean(),3) for m in M})
    pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
    print('\nP(col wrong | row wrong)');print(pd.DataFrame([[(E[a]&E[b]).sum()/E[a].sum() for b in M] for a in M],index=M,columns=M).round(2))
    print('\nJaccard');print(pd.DataFrame([[(E[a]&E[b]).sum()/(E[a]|E[b]).sum() for b in M] for a in M],index=M,columns=M).round(2))
    print('\nagreement of predictions');print(pd.DataFrame([[(P[a]==P[b]).mean() for b in M] for a in M],index=M,columns=M).round(2))
    print('\nper-class error rate');print(pd.DataFrame({m:pd.Series(E[m]).groupby(y).mean() for m in M}).round(2))
    print('\npredicted class counts');print(pd.DataFrame({m:pd.Series(P[m]).value_counts() for m in M}).fillna(0).astype(int).sort_index())
    # unique errors: wrong in alcohol-only vs fixed by all-features
    a=E['alcohol_only'];b=E['all']
    print('\nalcohol-only wrong & all-features right:',(a&~b).sum(),' reverse:',(~a&b).sum(),' both wrong:',(a&b).sum())
    print('no_alcohol wrong & all right:',(E['no_alcohol']&~b).sum(),'; all wrong & no_alcohol right:',(~E['no_alcohol']&b).sum(),'; both wrong',(E['no_alcohol']&b).sum())

def run_disagree():
    import base_models as bm
    from lightgbm import LGBMRegressor
    from scipy.stats import mannwhitneyu
    tr,_=load_data(); y=tr[TARGET].values; labels=np.arange(3,9)
    S={}
    for n,fs in {'all':FEATURES,'alc':['alcohol']}.items():
        s=np.zeros(len(y))
        for a,b in folds(y):
            s[b]=LGBMRegressor(n_estimators=800,**bm.LGBM_BASE).fit(tr.iloc[a][fs],y[a]).predict(tr.iloc[b][fs])
        S[n]=s
    T={n:fit_thresholds_cd(y,S[n],labels) for n in S}
    P={n:apply_thresholds(S[n],T[n],labels) for n in S}
    print('cuts all',np.round(np.sort(T['all']),2),'\ncuts alc',np.round(np.sort(T['alc']),2))
    ca=P['all']==y; cb=P['alc']==y
    grp=np.where(ca&~cb,'A_all_right',np.where(~ca&cb,'B_alc_right',np.where(ca&cb,'both_right','both_wrong')))
    tr['grp']=grp; tr['yp_all']=P['all']; tr['yp_alc']=P['alc']
    print(tr.grp.value_counts())
    dis=tr[tr.grp.isin(['A_all_right','B_alc_right'])]
    print('\nWhat each model predicted / truth in disagreement wines')
    print(pd.crosstab([dis.grp,dis.quality],[dis.yp_alc,dis.yp_all]))
    # distance of the all-feature score to its nearest cut, relative to typical
    def dcut(s,t): return np.min(np.abs(s[:,None]-np.sort(t)[None,:]),1)
    tr['d_all']=dcut(S['all'],T['all']); tr['d_alc']=dcut(S['alc'],T['alc'])
    tr['score_gap']=S['all']-S['alc']
    print('\nmedian distance to nearest cut (score units)')
    print(tr.groupby('grp')[['d_all','d_alc']].median().round(3))
    print('\nmedian |score_all-score_alc|');print(tr.groupby('grp').score_gap.apply(lambda x:x.abs().median()).round(3))
    print('\nfeature means by group (z-scored vs whole train)')
    z=(tr[FEATURES]-tr[FEATURES].mean())/tr[FEATURES].std()
    z['grp']=tr.grp
    print(z.groupby('grp').mean().T.round(2))
    # A vs B tests
    A=tr[tr.grp=='A_all_right'];B=tr[tr.grp=='B_alc_right']
    print('\nA vs B (MWU p) , means');
    for f in FEATURES: print(f'{f:22s} A={A[f].mean():8.3f} B={B[f].mean():8.3f} p={mannwhitneyu(A[f],B[f]).pvalue:.3f}')
    # direction: in A, did the extra features push score toward truth?
    print('\nalcohol zone counts');print(pd.crosstab(np.floor(tr.alcohol).clip(8,13),tr.grp))
    # disagreement among wines vs others: which wines are disagreed on overall
    tr['dis']=tr.yp_all!=tr.yp_alc
    print('\nprediction differs for',tr.dis.sum(),'wines; of those, correct-all',(tr.dis&ca).sum(),'correct-alc',(tr.dis&cb).sum(),'neither',(tr.dis&~ca&~cb).sum())
    print(pd.crosstab(tr[tr.dis].quality,[tr[tr.dis].yp_alc,tr[tr.dis].yp_all]))

def run_tree():
    from sklearn.tree import DecisionTreeRegressor, export_text
    from sklearn.metrics import confusion_matrix
    pd.set_option('display.width',250)
    tr,_=load_data(); y=tr[TARGET].values; labels=np.arange(3,9); a=tr[['alcohol']].values
    sL=np.load('oof/lgbm_reg.npz')['oof_score']
    sT=np.zeros(len(y))
    for i,b in folds(y): sT[b]=DecisionTreeRegressor(max_depth=3,min_samples_leaf=100,random_state=42).fit(a[i],y[i]).predict(a[b])
    P={'LGBM':apply_thresholds(sL,fit_thresholds_cd(y,sL,labels),labels),'Tree':apply_thresholds(sT,fit_thresholds_cd(y,sT,labels),labels)}
    for k,p in P.items():
        print(k,'QWK %.4f acc %.3f MAE %.3f'%(qwk(y,p),(p==y).mean(),np.abs(p-y).mean()),'pred counts',dict(zip(*np.unique(p,return_counts=True))))
        print(pd.DataFrame(confusion_matrix(y,p,labels=labels),index=labels,columns=labels))
    L,T=P['LGBM'],P['Tree']
    print('\nagree %.3f; differ on %d'%((L==T).mean(),(L!=T).sum()))
    print('LGBM right/Tree wrong',((L==y)&(T!=y)).sum(),' Tree right/LGBM wrong',((T==y)&(L!=y)).sum(),' both wrong',((T!=y)&(L!=y)).sum())
    print('\nper-class recall');print(pd.DataFrame({k:pd.Series(p==y).groupby(y).mean() for k,p in P.items()}).round(3))
    # QWK per fold
    qs=np.array([[qwk(y[b],P[k][b]) for k in P] for _,b in folds(y)]);print('\nfold QWK (LGBM,Tree)\n',qs.round(4),'\nmean',qs.mean(0).round(4),'diff sd',(qs[:,0]-qs[:,1]).std().round(4))
    # by alcohol band: error rate
    tr['L']=L!=y;tr['T']=T!=y;tr['bin']=pd.cut(tr.alcohol,[0,9.5,10,10.5,11,11.5,12,12.65,20])
    print('\nerror rate by alcohol bin');print(tr.groupby('bin',observed=True).agg(n=('L','size'),LGBM=('L','mean'),Tree=('T','mean')).round(3))
    # squared error cost by bin
    tr['cL']=(L-y)**2;tr['cT']=(T-y)**2
    print('\nsquared error cost by bin');print(tr.groupby('bin',observed=True)[['cL','cT']].sum())
    # does LGBM differ from tree inside tree leaves
    m=DecisionTreeRegressor(max_depth=3,min_samples_leaf=100,random_state=42).fit(a,y)
    print(export_text(m,feature_names=['alcohol']))
    # when differ: direction
    d=tr[L!=T]; print('\nwhen they differ: LGBM minus Tree class')
    print(pd.crosstab(d.quality,[L[L!=T]-T[L!=T]]))
    # does lgbm 's extra features sort by direction: within disagreements, is LGBM closer to truth?
    print('mean |err| on differ wines: LGBM %.3f Tree %.3f'%(np.abs(L-y)[L!=T].mean(),np.abs(T-y)[L!=T].mean()))

def run_hybrid():
    from sklearn.tree import DecisionTreeRegressor
    tr,_=load_data(); y=tr[TARGET].values; labels=np.arange(3,9); a=tr[['alcohol']].values; alc=tr.alcohol.values
    sL=np.load('oof/lgbm_reg.npz')['oof_score']
    sT=np.zeros(len(y))
    for i,b in folds(y): sT[b]=DecisionTreeRegressor(max_depth=3,min_samples_leaf=100,random_state=42).fit(a[i],y[i]).predict(a[b])
    L=apply_thresholds(sL,fit_thresholds_cd(y,sL,labels),labels); T=apply_thresholds(sT,fit_thresholds_cd(y,sT,labels),labels)
    edges=[0,9.5,10,10.5,11,11.5,12,12.65,99]; zone=np.digitize(alc,edges[1:-1])  # 8 zones
    print('base: LGBM %.4f Tree %.4f'%(qwk(y,L),qwk(y,T)))
    def pick(idx,metric):
        use_tree=np.zeros(8,bool)
        for z in range(8):
            m=idx&(zone==z)
            use_tree[z]=metric(T[m],y[m])<metric(L[m],y[m])
        return use_tree
    mse=lambda p,t:((p-t)**2).sum(); err=lambda p,t:(p!=t).sum()
    allr=np.ones(len(y),bool)
    for nm,met in [('squared error',mse),('0/1 error',err)]:
        ut=pick(allr,met); H=np.where(ut[zone],T,L)
        print(f'\n[{nm}] in-sample choice: tree zones={[ (edges[z],edges[z+1]) for z in range(8) if ut[z]]}  QWK {qwk(y,H):.4f}  (optimistic)')
        # nested: choose zones from other folds only
        H2=L.copy(); chosen=[]
        for _,b in folds(y):
            idx=np.ones(len(y),bool); idx[b]=False
            ut=pick(idx,met); chosen.append(np.where(ut)[0].tolist()); H2[b]=np.where(ut[zone[b]],T[b],L[b])
        print(f'  nested (zones chosen on the other 4 folds): QWK {qwk(y,H2):.4f}; zones picked per fold: {chosen}')
        fq=[qwk(y[b],H2[b])-qwk(y[b],L[b]) for _,b in folds(y)]; print('  per-fold gain vs LGBM',np.round(fq,4),'mean %.4f'%np.mean(fq))
    # hand rule
    H3=np.where(alc>12.65,T,L); print('\nhand rule: tree only above 12.65%%: QWK %.4f (gain %.4f)'%(qwk(y,H3),qwk(y,H3)-qwk(y,L)))
    H4=np.where(alc>12.65,T,np.where(alc>12,L,T)); print('tree everywhere except 12-12.65: %.4f'%qwk(y,H4))
    # bootstrap noise of the hand-rule gain
    rng=np.random.default_rng(0); g=[]
    for _ in range(500):
        s=rng.integers(0,len(y),len(y)); g.append(qwk(y[s],H3[s])-qwk(y[s],L[s]))
    print('bootstrap gain of hand rule: mean %.4f 95%% CI [%.4f, %.4f]'%(np.mean(g),*np.percentile(g,[2.5,97.5])))
    print('wines in >12.65:',(alc>12.65).sum(),' differing predictions there:',((L!=T)&(alc>12.65)).sum())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "models"
    globals()[f"run_{cmd}"]()
