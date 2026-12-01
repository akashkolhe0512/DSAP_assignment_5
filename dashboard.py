import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
st.set_page_config(page_title='HR Analytics',layout='wide')
st.title('Employee Attrition Analytics Platform')
if not Path('artifacts/model.joblib').exists():
    st.info('Run train.py with the IBM HR CSV first.'); st.stop()
df=pd.read_csv('artifacts/workforce.csv'); bundle=joblib.load('artifacts/model.joblib')
if 'Department' in df:
    dept=st.sidebar.multiselect('Department',df.Department.unique(),default=list(df.Department.unique())); df=df[df.Department.isin(dept)]
if df.empty: st.warning('Select at least one department'); st.stop()
rate=df.Attrition.eq('Yes').mean(); a,b,c=st.columns(3); a.metric('Employees',len(df)); b.metric('Attrition rate',f'{rate:.1%}'); c.metric('Retention rate',f'{1-rate:.1%}')
if 'Department' in df: st.subheader('Attrition by department'); st.bar_chart(df.assign(left=df.Attrition.eq('Yes').astype(int)).groupby('Department').left.mean()*100)
st.subheader('Risk categories (held-out employees only)'); st.bar_chart(df[df.RiskProbability.notna()].RiskCategory.value_counts())
st.subheader('Workforce demographics')
for col in ['Age','Gender','JobRole']:
    if col in df: st.bar_chart(df[col].value_counts().sort_index())
st.subheader('Model comparison'); st.dataframe(pd.read_csv('artifacts/metrics.csv')); st.caption('No time series is available in the IBM snapshot; department comparisons are cross-sectional.')
st.subheader('Predict an employee'); sample=df.iloc[0]; features=bundle['features']; values={}
with st.form('prediction'):
    for col in features:
        if pd.api.types.is_numeric_dtype(df[col]): values[col]=st.number_input(col,value=float(sample[col]))
        else: values[col]=st.selectbox(col,df[col].dropna().unique().tolist())
    if st.form_submit_button('Predict'):
        p=bundle['pipeline'].predict_proba(pd.DataFrame([values])[features])[0,1]; st.metric('Estimated attrition probability',f'{p:.1%}'); st.write('High' if p>=.6 else 'Medium' if p>=.3 else 'Low')
