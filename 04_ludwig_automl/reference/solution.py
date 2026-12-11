"""Spaceship Titanic: reproducible CatBoost cross-validation and submission.
Run: python solution.py --data data --out results
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix

SEED=42
SPEND=['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']

def engineer(train, test):
    # No target-based aggregation: test information used only for unsupervised group counts.
    a=pd.concat([train.drop(columns=['Transported']),test],ignore_index=True)
    x=a.copy()
    parts=x['PassengerId'].str.split('_',expand=True)
    x['GroupId']=parts[0]
    x['GroupMember']=pd.to_numeric(parts[1],errors='coerce')
    x['GroupSize']=x.groupby('GroupId')['PassengerId'].transform('size')
    x['IsSolo']=(x['GroupSize']==1).astype(int)
    cab=x['Cabin'].str.split('/',expand=True)
    x['Deck']=cab[0]
    x['CabinNumber']=pd.to_numeric(cab[1],errors='coerce')
    x['Side']=cab[2]
    x['CabinBlock']=(x['CabinNumber']//100)
    x['CabinCount']=x.groupby('Cabin')['PassengerId'].transform('size')
    x['Surname']=x['Name'].fillna('').str.split().str[-1].replace('',np.nan)
    x['SurnameCount']=x.groupby('Surname')['PassengerId'].transform('size')
    x['GroupSurnameCount']=x.groupby(['GroupId','Surname'])['PassengerId'].transform('size')
    x['GroupHomePlanetNunique']=x.groupby('GroupId')['HomePlanet'].transform('nunique')
    x['GroupDestinationNunique']=x.groupby('GroupId')['Destination'].transform('nunique')
    x['GroupCryoNunique']=x.groupby('GroupId')['CryoSleep'].transform('nunique')
    x['AgeMissing']=x['Age'].isna().astype(int)
    for c in SPEND:
        x[c+'Missing']=x[c].isna().astype(int)
        x[c]=x[c].fillna(0)
        x['Log'+c]=np.log1p(x[c])
    x['TotalSpend']=x[SPEND].sum(axis=1)
    x['LogTotalSpend']=np.log1p(x['TotalSpend'])
    x['NoSpend']=(x['TotalSpend']==0).astype(int)
    x['SpendCount']=(x[SPEND]>0).sum(axis=1)
    x['LuxurySpend']=x['Spa']+x['VRDeck']
    x['EssentialSpend']=x['RoomService']+x['FoodCourt']
    x['SpendPerPerson']=x['TotalSpend']/x['GroupSize'].clip(lower=1)
    x['CryoAndSpend']=((x['CryoSleep']==True)&(x['TotalSpend']>0)).astype(int)
    x['AgeBand']=pd.cut(x['Age'],bins=[-1,12,18,25,35,50,70,120],labels=False)
    x['Child']=(x['Age']<13).astype(float)
    x.loc[x['Age'].isna(),'Child']=np.nan
    x['CabinPosition']=x['CabinNumber']/x.groupby('Deck')['CabinNumber'].transform('max')
    # Remove identifiers and high-cardinality names; retain robust derived features.
    x=x.drop(columns=['PassengerId','Name','Cabin','GroupId','Surname'])
    cats=list(x.select_dtypes(include=['object','category','bool']).columns)
    for c in cats:
        x[c]=x[c].astype('object').where(x[c].notna(),'Missing').astype(str)
    for c in x.columns.difference(cats):
        x[c]=pd.to_numeric(x[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
        x[c]=x[c].fillna(-999)
    return x.iloc[:len(train)].reset_index(drop=True),x.iloc[len(train):].reset_index(drop=True),cats

def main(data='data',out='results',iterations=650,folds=5):
    data=Path(data);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    tr=pd.read_csv(data/'train.csv');te=pd.read_csv(data/'test.csv');sample=pd.read_csv(data/'sample_submission.csv')
    assert tr['Transported'].notna().all()
    assert te['PassengerId'].equals(sample['PassengerId'])
    X,T,cats=engineer(tr,te)
    y=tr['Transported'].astype(int).to_numpy()
    skf=StratifiedKFold(n_splits=folds,shuffle=True,random_state=SEED)
    oof=np.zeros(len(tr)); test_preds=np.zeros(len(te)); scores=[]; importances=[]
    for k,(a,b) in enumerate(skf.split(X,y),1):
        model=CatBoostClassifier(iterations=iterations,depth=6,learning_rate=0.045,
            loss_function='Logloss',eval_metric='Accuracy',l2_leaf_reg=5,
            random_seed=SEED+k,verbose=False,thread_count=-1)
        model.fit(X.iloc[a],y[a],cat_features=cats,eval_set=(X.iloc[b],y[b]),
                  early_stopping_rounds=110,verbose=False)
        oof[b]=model.predict_proba(X.iloc[b])[:,1]
        test_preds+=model.predict_proba(T)[:,1]/folds
        score=accuracy_score(y[b],oof[b]>=0.5);scores.append(score)
        importances.append(model.get_feature_importance())
        print('Fold %d: accuracy %.5f, best_iteration %d'%(k,score,model.best_iteration_))
    # Threshold selected only on out-of-fold predictions, not Kaggle hidden test.
    thresholds=np.arange(0.43,0.571,0.005)
    accs=[accuracy_score(y,oof>=t) for t in thresholds]
    best_t=float(thresholds[int(np.argmax(accs))])
    print('OOF accuracy at 0.5: %.5f'%accuracy_score(y,oof>=0.5))
    print('OOF optimized threshold: %.3f; accuracy %.5f'%(best_t,max(accs)))
    print('Confusion matrix:\n',confusion_matrix(y,oof>=best_t))
    sub=sample.copy();sub['Transported']=test_preds>=best_t
    sub.to_csv(out/'submission.csv',index=False)
    pd.DataFrame({'PassengerId':tr.PassengerId,'Actual':y,'OOF_probability':oof}).to_csv(out/'oof_predictions.csv',index=False)
    pd.DataFrame({'PassengerId':te.PassengerId,'Probability':test_preds}).to_csv(out/'test_probabilities.csv',index=False)
    pd.DataFrame({'feature':X.columns,'importance':np.mean(importances,axis=0)}).sort_values('importance',ascending=False).to_csv(out/'feature_importance.csv',index=False)
    pd.DataFrame({'fold':range(1,folds+1),'accuracy':scores}).to_csv(out/'cv_scores.csv',index=False)
    (out/'metrics.txt').write_text('Fold accuracies: '+str(scores)+'\nOOF accuracy 0.5: '+str(accuracy_score(y,oof>=0.5))+'\nOptimized threshold: '+str(best_t)+'\nOOF accuracy optimized: '+str(max(accs))+'\n',encoding='utf-8')
    print('Saved',out/'submission.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='data');p.add_argument('--out',default='results');p.add_argument('--iterations',type=int,default=650);p.add_argument('--folds',type=int,default=5)
    args=p.parse_args();main(args.data,args.out,args.iterations,args.folds)
