import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# load and train the model once, cache it so the app doesn't retrain every time
@st.cache_resource
def load_model():
    # load the dataset
    df=pd.read_csv("data/diabetic_data.csv")
    df=df[[
        "age","time_in_hospital","num_lab_procedures",
        "num_medications","number_outpatient",
        "number_emergency","number_inpatient",
        "diag_1","readmitted"
    ]]
    # convert readmitted to binary
    df["readmitted"]=df["readmitted"].apply(lambda x:1 if x=="<30" else 0)
    # clean missing values
    df.replace("?",np.nan,inplace=True)
    df.dropna(inplace=True)
    # encode categorical columns
    df=pd.get_dummies(df,columns=["age","diag_1"],drop_first=True)
    X=df.drop("readmitted",axis=1)
    y=df["readmitted"]
    # scale features and train the model
    scaler=StandardScaler()
    X_scaled=scaler.fit_transform(X)
    rf=RandomForestClassifier(n_estimators=100,random_state=42,class_weight={0:1,1:10})
    rf.fit(X_scaled,y)
    return rf,scaler,X.columns

rf,scaler,columns=load_model()

# set up the page
st.set_page_config(page_title="Hospital Readmission Risk Predictor",page_icon="🏥")
st.title("Hospital Readmission Risk Predictor")
st.write("Enter patient details below to predict 30-day readmission risk.")
st.divider()

# input sliders split into two columns
col1,col2=st.columns(2)
with col1:
    age=st.selectbox("Age Group",["[0-10)","[10-20)","[20-30)","[30-40)","[40-50)","[50-60)","[60-70)","[70-80)","[80-90)","[90-100)"])
    time_in_hospital=st.slider("Days in Hospital",1,14,4)
    num_medications=st.slider("Number of Medications",1,50,15)
    num_lab_procedures=st.slider("Lab Procedures",1,100,40)
with col2:
    number_emergency=st.slider("Emergency Visits (past year)",0,10,0)
    number_inpatient=st.slider("Inpatient Visits (past year)",0,10,0)
    number_outpatient=st.slider("Outpatient Visits (past year)",0,10,0)

st.divider()

# when the button is clicked, run the prediction
if st.button("Predict Readmission Risk",type="primary"):
    # build a sample with all features set to 0, then fill in user inputs
    sample_dict={col:0 for col in columns}
    sample_dict["time_in_hospital"]=time_in_hospital
    sample_dict["num_medications"]=num_medications
    sample_dict["num_lab_procedures"]=num_lab_procedures
    sample_dict["number_emergency"]=number_emergency
    sample_dict["number_inpatient"]=number_inpatient
    sample_dict["number_outpatient"]=number_outpatient
    # set the selected age group to 1
    age_col=f"age_{age}"
    if age_col in sample_dict:
        sample_dict[age_col]=1
    sample_df=pd.DataFrame([sample_dict])
    # get the predicted probability of readmission
    prob=rf.predict_proba(
        scaler.transform(sample_df)
    )[0][1]
    # assign risk level based on probability
    if prob<0.10:
        risk="Low Risk"
        color="success"
    elif prob<0.20:
        risk="Medium Risk"
        color="warning"
    else:
        risk="High Risk"
        color="error"
    # show the result
    st.subheader("Prediction Result")
    if color=="success":
        st.success(f"{risk} — Readmission probability: {prob:.1%}")
    elif color=="warning":
        st.warning(f"{risk} — Readmission probability: {prob:.1%}")
    else:
        st.error(f"{risk} — Readmission probability: {prob:.1%}")
    # progress bar as a visual indicator of risk
    st.progress(float(prob))
    st.caption("Risk threshold: Low < 10% | Medium 10–20% | High > 20%")