# Student Pass/Fail Prediction using Machine Learning

## Project Overview

Student Pass/Fail Prediction is a Machine Learning classification project developed using Python.

The main objective is to predict whether a student will pass or fail based on three important features:

- Study Hours
- Attendance
- Previous Marks

This project uses Logistic Regression, a supervised Machine Learning algorithm, to classify students into two categories:

- 0 = Fail
- 1 = Pass

The model also predicts the probability of a student passing or failing.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Logistic Regression

## Algorithm Used

**Logistic Regression**

Logistic Regression is a supervised Machine Learning classification algorithm used to predict categorical outcomes.

In this project, it predicts whether a student will pass or fail based on academic performance data.

## Dataset Description

The dataset contains the following features:

| Feature | Description |
|---|---|
| Study_Hours | Number of hours studied |
| Attendance | Student attendance percentage |
| Previous_Marks | Previously obtained marks |
| Passed | Target variable (0 = Fail, 1 = Pass) |

The project uses illustrative sample data for model development and demonstration.

## Project Workflow

1. Create the student dataset.
2. Convert the dataset into a Pandas DataFrame.
3. Separate input features and target variable.
4. Split the dataset into training and testing sets.
5. Perform feature scaling using StandardScaler.
6. Train the Logistic Regression model.
7. Predict student pass/fail results.
8. Evaluate model performance.
9. Predict a new student's result.
10. Display pass and fail probabilities.

## Machine Learning Concepts Used

### 1. Train-Test Split

Divides the dataset into training and testing data.

- 75% Training data
- 25% Testing data

### 2. Feature Scaling

Uses StandardScaler to standardize numerical features.

### 3. Model Training

Uses Logistic Regression to learn patterns from labelled student data.

### 4. Model Prediction

Predicts whether a student will pass or fail.

### 5. Probability Prediction

Uses `predict_proba()` to calculate the probability of passing and failing.

## Model Evaluation

The project evaluates the model using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score

## Understanding Prediction Mistakes

**False Positive:**
Predicting Pass for a student who actually fails.

**False Negative:**
Predicting Fail for a student who actually passes.

These mistakes are important when evaluating the reliability of a student performance prediction system.

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## How to Run

1. Clone or download the repository.
2. Open the project in VS Code.
3. Install the required libraries.
4. Run the Python program:

```bash
python pass_fail_prediction.py
```

## Expected Output

The program displays:

- Student dataset
- Model training status
- Actual test values
- Predicted test values
- Model accuracy
- Confusion matrix
- Classification report
- New student pass/fail prediction
- Pass probability
- Fail probability

## Future Enhancements

- Use a larger real-world student dataset.
- Improve model accuracy.
- Compare Logistic Regression with other classification algorithms.
- Visualize student performance.
- Develop a web application using Flask or Streamlit.

## Author

Developed as a beginner Machine Learning classification project using Python.
