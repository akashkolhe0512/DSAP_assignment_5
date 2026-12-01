import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
app=FastAPI(title='Employee Attrition API')
@app.post('/predict')
def predict(employee:dict):
    bundle=joblib.load('artifacts/model.joblib')
    missing=set(bundle['features'])-employee.keys()
    if missing: raise HTTPException(422,detail={'missing':sorted(missing)})
    try:
        frame=pd.DataFrame([employee])[bundle['features']]
        p=float(bundle['pipeline'].predict_proba(frame)[0,1])
    except (ValueError,TypeError) as e: raise HTTPException(422,detail=str(e))
    return {'probability':p,'risk':'High' if p>=.6 else 'Medium' if p>=.3 else 'Low','prediction':int(p>=.5),'model':bundle['model']}
