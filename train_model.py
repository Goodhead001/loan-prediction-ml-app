import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("train.csv")

# Remove Loan_ID
data = data.drop("Loan_ID", axis=1)

# Convert target
data['Loan_Status'] = data['Loan_Status'].map({'Y':1,'N':0})

# Convert categorical columns
data['Gender'] = data['Gender'].map({'Male':1,'Female':0})

data['Married'] = data['Married'].map({'Yes':1,'No':0})

data['Education'] = data['Education'].map({
'Graduate':1,
'Not Graduate':0})

data['Self_Employed'] = data['Self_Employed'].map({
'Yes':1,
'No':0})

data['Property_Area'] = data['Property_Area'].map({
'Urban':2,
'Semiurban':1,
'Rural':0})

data['Dependents'] = data['Dependents'].replace('3+',3)

# Fill missing values
data = data.fillna(0)

# Features
X = data.drop('Loan_Status',axis=1)

# Target
y = data['Loan_Status']

# Split data
X_train,X_test,y_train,y_test = train_test_split(
X,y,test_size=0.2,random_state=42)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train,y_train)

# Test accuracy
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test,predictions)

print("Accuracy:",accuracy)

# Save model
pickle.dump(model,open("model.pkl","wb"))

print("Model saved")