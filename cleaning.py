import pandas as pd
import sklearn

df = pd.read_csv('Covid Data.csv')
df = df.drop('CLASIFFICATION_FINAL', axis=1)
df = df.drop('MEDICAL_UNIT', axis=1)
df = df.drop('PATIENT_TYPE', axis=1)
df['DATE_DIED'] = (df['DATE_DIED'] != '9999-99-99').astype(int)
df = df.replace([97, 99], pd.NA)
df['INTUBED'] = df['INTUBED'].fillna(-1)
df['ICU'] = df['ICU'].fillna(-1)
df.loc[df['SEX'] == 2, 'PREGNANT'] = 2
df.loc[df['PREGNANT'].isna() & (df['SEX'] == 1), 'PREGNANT'] = 2
df = df.dropna(subset=['AGE', 'PNEUMONIA'])
df = df.rename(columns={'DATE_DIED': 'DEATH'})
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

X = df.drop('DEATH', axis=1)
y = df['DEATH']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3,random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate Validation Set

y_val_pred = model.predict(X_val)
print("Validation")
print("Accuracy:", accuracy_score(y_val, y_val_pred))
print("Precision:", precision_score(y_val, y_val_pred))
print("Recall:", recall_score(y_val, y_val_pred))
print("F1 Score:", f1_score(y_val, y_val_pred))

# Evaluate Testing Set

print("\n\n")
print("Test")
y_test_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_test_pred))
print("Precision:", precision_score(y_test, y_test_pred))
print("Recall:", recall_score(y_test, y_test_pred))
print("F1 Score:", f1_score(y_test, y_test_pred))

print('Summary:\n', df.describe())
print(df.isna().sum())
df.to_csv("Covid_Data_Cleaned.csv", index = False)