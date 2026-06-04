import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load dataset
df = pd.read_csv("Churn.csv")

#  remove customer ID
df.drop("customerID", axis=1, inplace=True)
# print(df.dtypes)

# convert total charges to numeric value
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# fill missing values
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
# print(df.dtypes)

# Customer churn prediction visualization w.r.t tenure:
tenure_churn_no = df[df.Churn=="No"].tenure
tenure_churn_yes = df[df.Churn=="Yes"].tenure 
plt.xlabel("tenure")
plt.ylabel("number of customers")
plt.title("Customer churn prediction visualization")
plt.hist([tenure_churn_yes , tenure_churn_no], color=['green','red'], label=['Churn=yes','Churn=no'])
plt.legend()
plt.show()

# Encode Categorical Columns
print("\nBefore Encoding:")
print(df.head())
for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = LabelEncoder().fit_transform(df[col])
print("\nAfter Encoding:")
print(df.head)

# Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42)

# Train Model
model = DecisionTreeClassifier(max_depth=5, random_state=42)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Results
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop Important Features")
print(importance.head(10))