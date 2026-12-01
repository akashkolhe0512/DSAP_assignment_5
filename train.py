import argparse, json
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def train(path):
    df=pd.read_csv(path)
    y=df.Attrition.map({'Yes':1,'No':0})
    if y.isna().any(): raise ValueError('Attrition must contain Yes/No')
    X=df.drop(columns=['Attrition','EmployeeNumber','EmployeeCount','Over18','StandardHours'],errors='ignore')
    X=X.drop(columns=[c for c in X if X[c].nunique()<=1])
    num=X.select_dtypes(include='number').columns.tolist(); cat=[c for c in X if c not in num]
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])
    models={'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced'), 'Random Forest':RandomForestClassifier(n_estimators=200,class_weight='balanced',random_state=42), 'Neural Network':MLPClassifier(hidden_layer_sizes=(64,32),max_iter=500,early_stopping=True,random_state=42), 'Gaussian Naive Bayes':GaussianNB(), 'Linear Discriminant Analysis':LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')}
    a,b,c,d=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    cv=StratifiedKFold(5,shuffle=True,random_state=42); rows=[]; fitted={}
    for name,model in models.items():
        pipe=Pipeline([('prep',pre),('model',model)])
        score=cross_val_score(pipe,a,c,cv=cv,scoring='roc_auc').mean()
        pipe.fit(a,c); p=pipe.predict(b); prob=pipe.predict_proba(b)[:,1]
        rows.append(dict(model=name,cv_auc=score,accuracy=accuracy_score(d,p),precision=precision_score(d,p,zero_division=0),recall=recall_score(d,p,zero_division=0),f1=f1_score(d,p,zero_division=0),roc_auc=roc_auc_score(d,prob)))
        fitted[name]=pipe
    results=pd.DataFrame(rows).sort_values('cv_auc',ascending=False); best=results.iloc[0].model
    out=Path('artifacts'); out.mkdir(exist_ok=True)
    joblib.dump({'pipeline':fitted[best],'features':X.columns.tolist(),'model':best},out/'model.joblib')
    results.to_csv(out/'metrics.csv',index=False)
    scored=df.copy(); scored['RiskProbability']=float('nan'); scored.loc[b.index,'RiskProbability']=fitted[best].predict_proba(b)[:,1]
    scored['RiskCategory']=pd.cut(scored.RiskProbability,[-.001,.3,.6,1],labels=['Low','Medium','High'],include_lowest=True).astype('string').fillna('Not scored (training set)')
    scored.to_csv(out/'workforce.csv',index=False)
    print(results.to_string(index=False)); print('Selected:',best)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); train(p.parse_args().data)
