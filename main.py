import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import(
    accuracy_score,precision_score,recall_score,
    f1_score,confusion_matrix,ConfusionMatrixDisplay,roc_auc_score,roc_curve
)

# make a folder to save all the plots
os.makedirs("plots",exist_ok=True)

# load the dataset
df=pd.read_csv("data/diabetic_data.csv")

# keep only the columns we actually need
df=df[[
    "patient_nbr","age","gender","time_in_hospital",
    "num_lab_procedures","num_medications",
    "number_outpatient","number_emergency","number_inpatient",
    "diag_1","readmitted"
]]

# replace missing values and remove duplicates
df.replace("?",np.nan,inplace=True)
df.dropna(inplace=True)
df=df.drop_duplicates(subset="patient_nbr")

# convert readmitted to binary: 1 if readmitted within 30 days, 0 otherwise
df["readmitted"]=df["readmitted"].apply(lambda x:1 if x=="<30" else 0)

# connect to sqlite and set up the database
conn=sqlite3.connect("hospital.db")
cursor=conn.cursor()

# drop old tables if they exist so we start fresh
cursor.executescript("""
DROP TABLE IF EXISTS readmissions;
DROP TABLE IF EXISTS diagnoses;
DROP TABLE IF EXISTS visits;
DROP TABLE IF EXISTS patients;
""")

# create the patients table
cursor.execute("""
CREATE TABLE patients(
    patient_id INTEGER PRIMARY KEY,
    age TEXT,
    gender TEXT
)
""")

# create the visits table
cursor.execute("""
CREATE TABLE visits(
    visit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER,
    time_in_hospital INTEGER,
    num_lab_procedures INTEGER,
    num_medications INTEGER,
    number_outpatient INTEGER,
    number_emergency INTEGER,
    number_inpatient INTEGER,
    FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
)
""")

# create the diagnoses table
cursor.execute("""
CREATE TABLE diagnoses(
    diagnosis_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER,
    diag_1 TEXT,
    FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
)
""")

# create the readmissions table
cursor.execute("""
CREATE TABLE readmissions(
    readmission_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER,
    readmitted INTEGER,
    FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
)
""")

# insert each patient's data into the database
for _,row in df.iterrows():
    pid=int(row["patient_nbr"])

    cursor.execute(
        "INSERT OR IGNORE INTO patients VALUES(?,?,?)",
        (pid,row["age"],row["gender"])
    )

    cursor.execute("""
    INSERT INTO visits(
        patient_id,time_in_hospital,num_lab_procedures,
        num_medications,number_outpatient,
        number_emergency,number_inpatient
    )
    VALUES(?,?,?,?,?,?,?)
    """,
    (
        pid,row["time_in_hospital"],row["num_lab_procedures"],
        row["num_medications"],row["number_outpatient"],
        row["number_emergency"],row["number_inpatient"]
    ))

    cursor.execute(
        "INSERT INTO diagnoses(patient_id,diag_1) VALUES(?,?)",
        (pid,row["diag_1"])
    )

    cursor.execute(
        "INSERT INTO readmissions(patient_id,readmitted) VALUES(?,?)",
        (pid,int(row["readmitted"]))
    )

conn.commit()

# run some sql queries to explore the data
print("\n")
print("SQL QUERY RESULTS")
print("-" * 20)

# average hospital stay
q1=pd.read_sql(
    "SELECT AVG(time_in_hospital) AS avg_stay FROM visits",
    conn
)
print(f"Avg hospital stay: {q1['avg_stay'][0]:.2f} days")

# overall readmission rate
q2=pd.read_sql(
    "SELECT AVG(readmitted) AS readmit_rate FROM readmissions",
    conn
)
print(f"Overall readmission rate: {q2['readmit_rate'][0]:.2%}")

# how many patients were on more than 20 medications
q3=pd.read_sql(
    "SELECT COUNT(*) AS high_med FROM visits WHERE num_medications > 20",
    conn
)
print(f"Patients with >20 medications: {q3['high_med'][0]}")

# readmission rate broken down by age group using a join
q4=pd.read_sql("""
SELECT p.age,AVG(r.readmitted) AS readmit_rate
FROM patients p
JOIN readmissions r
ON p.patient_id=r.patient_id
GROUP BY p.age
ORDER BY readmit_rate DESC
""",conn)

print("\nReadmission rate by age group:")
print(q4.to_string(index=False))

# get emergency visits and readmission status for plotting
q5=pd.read_sql("""
SELECT v.number_emergency,r.readmitted
FROM visits v
JOIN readmissions r
ON v.patient_id=r.patient_id
""",conn)

conn.close()

# prepare data for machine learning
ml_df=df.drop(columns=["patient_nbr","gender"])
ml_df=pd.get_dummies(ml_df,columns=["age","diag_1"],drop_first=True)

X=ml_df.drop("readmitted",axis=1)
y=ml_df["readmitted"]

# split into train and test sets
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

# scale the features
scaler=StandardScaler()
X_train_sc=scaler.fit_transform(X_train)
X_test_sc=scaler.transform(X_test)

# plot for how many patients were vs weren't readmitted
plt.figure(figsize=(6,4))
sns.countplot(x="readmitted", hue="readmitted", data=df, palette="Set2", legend=False)
plt.xticks([0,1],["Not Readmitted","Readmitted <30 days"])
plt.title("Readmission Distribution")
plt.xlabel("Readmission Status")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("plots/readmission_distribution.png")
plt.close()

# plot for does longer hospital stay relate to readmission
plt.figure(figsize=(6,4))
sns.boxplot(x="readmitted", y="time_in_hospital", hue="readmitted", data=df, palette="Set2", legend=False)
plt.xticks([0,1],["Not Readmitted","Readmitted"])
plt.title("Hospital Stay Duration vs Readmission")
plt.tight_layout()
plt.savefig("plots/hospital_stay.png")
plt.close()

# plot for does number of medications relate to readmission
plt.figure(figsize=(6,4))
sns.boxplot(x="readmitted",y="num_medications",hue="readmitted",data=df,palette="Set2",legend=False)
plt.xticks([0,1],["Not Readmitted","Readmitted"])
plt.title("Number of Medications vs Readmission")
plt.tight_layout()
plt.savefig("plots/medications.png")
plt.close()

# plot for emergency visits vs readmission 
plt.figure(figsize=(6,4))
sns.boxplot(x="readmitted",y="number_emergency",hue="readmitted",data=q5,palette="Set2",legend=False)
plt.xticks([0,1],["Not Readmitted","Readmitted"])
plt.title("Emergency Visits vs Readmission")
plt.tight_layout()
plt.savefig("plots/sql_emergency.png")
plt.close()

# plot for which age groups get readmitted the most
plt.figure(figsize=(8,4))
sns.barplot(x="age", y="readmit_rate", hue="age", data=q4, palette="coolwarm", legend=False)
plt.title("Readmission Rate by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Readmission Rate")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("plots/readmission_by_age.png")
plt.close()

results={}

# train logistic regression
lr=LogisticRegression(max_iter=1000,class_weight="balanced")
lr.fit(X_train_sc,y_train)
y_pred_lr=lr.predict(X_test_sc)
y_prob_lr=lr.predict_proba(X_test_sc)[:,1]
results["Logistic Regression"]={
    "preds":y_pred_lr,
    "probs":y_prob_lr
}

# train decision tree
dt=DecisionTreeClassifier(
    max_depth=5,
    class_weight="balanced",
    random_state=42
)
dt.fit(X_train_sc,y_train)
y_pred_dt=dt.predict(X_test_sc)
y_prob_dt=dt.predict_proba(X_test_sc)[:,1]
results["Decision Tree"]={
    "preds":y_pred_dt,
    "probs":y_prob_dt
}

# train random forest with higher weight on readmitted class
rf=RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight={0:1,1:10}
)
rf.fit(X_train_sc,y_train)
y_prob_rf=rf.predict_proba(X_test_sc)[:,1]
# lower threshold to 0.3 to catch more readmissions
y_pred_rf=(y_prob_rf>0.3).astype(int)
results["Random Forest"]={
    "preds":y_pred_rf,
    "probs":y_prob_rf
}

# print results for all three models
print("\n")
print("MODEL PERFORMANCE")
print("-" * 20)
for name,r in results.items():
    print(f"\n{name}")
    print(f" Accuracy : {accuracy_score(y_test,r['preds']):.4f}")
    print(f" Precision: {precision_score(y_test,r['preds']):.4f}")
    print(f" Recall   : {recall_score(y_test,r['preds']):.4f}")
    print(f" F1       : {f1_score(y_test,r['preds']):.4f}")
    print(f" ROC-AUC  : {roc_auc_score(y_test,r['probs']):.4f}")

# plot roc curves for all models
plt.figure(figsize=(7,5))
colors=["steelblue","darkorange","forestgreen"]
for(name,r),color in zip(results.items(),colors):
    fpr,tpr,_=roc_curve(y_test,r["probs"])
    auc=roc_auc_score(y_test,r["probs"])
    plt.plot(fpr,tpr,label=f"{name} (AUC={auc:.3f})",color=color)
plt.plot([0,1],[0,1],"k--",label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.tight_layout()
plt.savefig("plots/roc_curves.png")
plt.close()

# confusion matrix for random forest
cm=confusion_matrix(y_test,y_pred_rf)
disp=ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Readmitted","Readmitted"]
)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png")
plt.close()

# which features mattered most for the random forest
feat_df=pd.DataFrame({
    "Feature":X.columns,
    "Importance":rf.feature_importances_
}).sort_values(by="Importance",ascending=False).head(10)

plt.figure(figsize=(8,5))
sns.barplot(
    x="Importance",
    y="Feature",
    hue="Feature",
    data=feat_df,
    palette="viridis",
    legend=False
)
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.savefig("plots/feature_importance.png")
plt.close()

# distribution of predicted probabilities for readmitted vs not
plt.figure(figsize=(7,4))
plt.hist(y_prob_rf[y_test==0],bins=40,alpha=0.6,label="Not Readmitted",color="steelblue")
plt.hist(y_prob_rf[y_test==1],bins=40,alpha=0.6,label="Readmitted",color="tomato")
plt.xlabel("Predicted Probability of Readmission")
plt.ylabel("Count")
plt.title("Predicted Risk Distribution")
plt.legend()
plt.tight_layout()
plt.savefig("plots/probability_distribution.png")
plt.close()

print("\nTop 10 features:")
print(feat_df.to_string(index=False))

# function to predict risk level for a single patient
def predict_risk(model, scaler, sample):
    prob = model.predict_proba(
        scaler.transform(sample)
    )[0][1]

    if prob < 0.3:
        return "Low Risk", prob
    elif prob < 0.7:
        return "Medium Risk", prob
    else:
        return "High Risk", prob

# test on a few different patients to show all risk levels
print("\nExample predictions:")
print("-" * 20)

for i in range(len(X)):
    risk_label,prob=predict_risk(rf,scaler,X.iloc[[i]])
    if risk_label=="Low Risk":
        row=X.iloc[i]
        print(f"\nLow Risk Patient (Patient index {i})")
        print(f" Age group     : {df['age'].iloc[i]}")
        print(f" Days in hosp  : {int(row['time_in_hospital'])}")
        print(f" Medications   : {int(row['num_medications'])}")
        print(f" Lab procedures: {int(row['num_lab_procedures'])}")
        print(f" Emergency visits: {int(row['number_emergency'])}")
        print(f" Predicted risk: {risk_label} (probability: {prob:.3f})")
        break

for i in range(len(X)):
    risk_label,prob=predict_risk(rf,scaler,X.iloc[[i]])
    if risk_label=="Medium Risk":
        row=X.iloc[i]
        print(f"\nMedium Risk Patient (Patient index {i})")
        print(f" Age group     : {df['age'].iloc[i]}")
        print(f" Days in hosp  : {int(row['time_in_hospital'])}")
        print(f" Medications   : {int(row['num_medications'])}")
        print(f" Lab procedures: {int(row['num_lab_procedures'])}")
        print(f" Emergency visits: {int(row['number_emergency'])}")
        print(f" Predicted risk: {risk_label} (probability: {prob:.3f})")
        break

for i in range(len(X)):
    risk_label,prob=predict_risk(rf,scaler,X.iloc[[i]])
    if risk_label=="High Risk":
        row=X.iloc[i]
        print(f"\nHigh Risk Patient (Patient index {i})")
        print(f" Age group     : {df['age'].iloc[i]}")
        print(f" Days in hosp  : {int(row['time_in_hospital'])}")
        print(f" Medications   : {int(row['num_medications'])}")
        print(f" Lab procedures: {int(row['num_lab_procedures'])}")
        print(f" Emergency visits: {int(row['number_emergency'])}")
        print(f" Predicted risk: {risk_label} (probability: {prob:.3f})")
        break

print("\nAll plots saved to /plots/")
print("Main.py finished running.")