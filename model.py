import kagglehub
path = kagglehub.dataset_download("fedesoriano/heart-failure-prediction")

import os

print(path)

os.listdir(path)

"""downloading the files"""

import pandas as pd
import os

file_path= os.path.join(path,"heart.csv")

df = pd.read_csv(file_path)

df.head

df.shape

df.shape

df.describe()

df.info

df.isnull().sum()

df["HeartDisease"].value_counts()

"""exploratory data analysis"""

import matplotlib.pyplot  as plt
import seaborn as sns

sns.countplot(x="HeartDisease",data = df)

plt.show()

"""data cleaning and preprocessing"""

'''
Task:
1. handlling the missing  values
2. fixing  data types
3. encoding the categorical  features
4. scaling numerical features
5. separating input (x) and target(y)

'''

# handing the missing values

df.isnull().sum()

# fixing the data types

categorical_cols = df.select_dtypes(include = ["object"]).columns
numerical_cols = df.select_dtypes(include =["int64","float64"]).columns


print("categorical_cols : ",categorical_cols.tolist())
print("numerical_cols :",numerical_cols)

#encoding the categorical cols


from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer



encoder = ColumnTransformer([
    ("Onenot",OneHotEncoder(drop="first"),categorical_cols)
], remainder = "passthrough")


df_encoded = encoder.fit_transform(df)

print("encoded shape :",df_encoded.shape)

import numpy as np

encoded_df = pd.DataFrame(df_encoded)
encoded_df.head()

X = encoded_df
y = df["HeartDisease"]

X.shape
y.shape

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "XGBoost": XGBClassifier(eval_metric='mlogloss')
}

results = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, predictions)
    results[name] = accuracy

results

sorted(results.items(), key=lambda x: x[1], reverse=True)

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("Best Model:", best_model_name)

y_pred = best_model.predict(X_test_scaled)

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, cmap="Blues", fmt='g')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.show()

import joblib

# Save model
joblib.dump(best_model, "best_model.pkl")

# Save scaler
joblib.dump(scaler, "scaler.pkl")

# Save encoder
joblib.dump(encoder, "encoder.pkl")

print("Model and preprocessing saved successfully")
