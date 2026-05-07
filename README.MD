# 30-Day Hospital Readmission Predictor

This project has the goal to predict whether a diabetic patient will be readmitted to the hospital within 30 days of discharge. 

## What it does

- Loads and cleans a real hospital dataset with 100k+ patient records
- Stores the data in a SQLite database with 4 related tables
- Runs SQL queries to find patterns in the data
- Trains 3 machine learning models, including Logistic Regression, Decision Tree, Random Forest
- Includes a Streamlit web app where you can input patient details and get a risk prediction

## Dataset

Diabetes 130-US Hospitals (1999-2008) from Kaggle.
Download it here: https://www.kaggle.com/datasets/brandao/diabetes
Located as `diabetic_data.csv` inside `data/` folder.

## Project Structure
DMDS Final Project/
├── main.py            # data loading, SQL, ML models, plots
├── app.py             # streamlit prediction app
├── data/
│   └── diabetic_data.csv
├── plots/             # auto-generated when you run main.py
├── hospital.db        # auto-generated when you run main.py
└── requirements.txt

## How to run

Install dependencies:
pip install -r requirements.txt

Run the main analysis:
python3 main.py

Run the web app:
streamlit run app.py

## Requirements
pandas
numpy
scikit-learn
matplotlib
seaborn
streamlit

## Results
- Overall readmission rate: 8.80%
- Logistic Regression performed the best for catching readmissions with a 53% recall and a AUC of 0.606
- The three most important predictors were number of lab procedures, number of medications, and time in hospital
- Patients aged 80-90 had the highest readmission rate at  about 10.4%, while patients under 10 had the lowest at  about 2%
- Random Forest achieved 89% accuracy but struggled with recall due to class imbalance, as only 9.8% of patients were actually readmitted

## Notes
Predicting 30-day readmission is a hard and abstract problem for real hospitals. Models trained on patient data alone tend to have decent performance since important factors like post-discharge care, keeping up with medicine/treatment, and social circumstances are not captured.
