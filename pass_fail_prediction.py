import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Create Dataset

data = {
    'Study_Hours': [
        1, 2, 3, 4, 5, 6, 7, 8, 2, 3,
        5, 6, 7, 1, 4, 8, 9, 2, 6, 7
    ],

    'Attendance': [
        40, 50, 55, 60, 65, 75, 80, 90, 45, 55,
        70, 85, 90, 35, 65, 95, 98, 50, 80, 88
    ],

    'Previous_Marks': [
        30, 35, 40, 45, 50, 60, 70, 85, 38, 42,
        65, 75, 80, 25, 55, 90, 95, 40, 70, 85
    ],

    'Passed': [
        0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
        1, 1, 1, 0, 1, 1, 1, 0, 1, 1
    ]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# 2. Separate Features and Target

X = df.drop(columns=['Passed'])

y = df['Passed']

# 3. Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 4. Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# 5. Train Logistic Regression Model

model = LogisticRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 6. Model Prediction

y_pred = model.predict(X_test)

print("\nActual Values:")
print(y_test.tolist())

print("\nPredicted Values:")
print(y_pred.tolist())

# 7. Model Evaluation

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Predict New Student

new_student = pd.DataFrame({
    'Study_Hours': [5],
    'Attendance': [75],
    'Previous_Marks': [65]
})

# Scale new student data

new_student_scaled = scaler.transform(new_student)

# Predict Pass or Fail

prediction = model.predict(new_student_scaled)

# Predict Probability

probability = model.predict_proba(new_student_scaled)

print("\nNew Student Prediction:")

if prediction[0] == 1:
    print("Result: PASS")
else:
    print("Result: FAIL")

print("Fail Probability:", probability[0][0] * 100, "%")

print("Pass Probability:", probability[0][1] * 100, "%")