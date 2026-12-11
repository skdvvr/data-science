"""Original feature engineering, without target-based aggregations."""
import numpy as np
import pandas as pd

SPEND = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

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
