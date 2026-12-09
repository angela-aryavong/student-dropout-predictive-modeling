# Student Dropout Predictive Modeling
# CIS 404 - Programming for Analytics & AI in Business
# Angela Aryavong
#
# Individual contribution: Predictive Modeling & Integration

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# Load the cleaned student dataset
df = pd.read_excel("dataset_cleaned_students.xlsx")


# Predictors used to predict student outcomes
features = [
    "Course",
    "Previous qualification",
    "Tuition fees up to date",
    "Scholarship holder",
    "Debtor",
    "Admission grade",
    "Previous qualification (grade)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Age at enrollment"
]

X = df[features]
y = df["Target"]


# Convert categorical variables into dummy variables
X = pd.get_dummies(
    X,
    columns=[
        "Course",
        "Previous qualification",
        "Tuition fees up to date",
        "Scholarship holder",
        "Debtor"
    ],
    drop_first=True
)


# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Standardize predictors to help logistic regression converge
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create and train logistic regression model
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)


# Evaluate model accuracy on test data
accuracy = model.score(X_test, y_test)
print("Logistic Regression Accuracy:", accuracy)


# Generate predictions
y_pred = model.predict(X_test)


# Display confusion matrix values
cmat = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cmat)


# Display precision, recall, and F1 scores
report = classification_report(y_test, y_pred)
print("\nClassification Report:")
print(report)


# Compare model accuracy with majority-class baseline
baseline_accuracy = y_test.value_counts().max() / len(y_test)
print("Majority-Class Baseline Accuracy:", baseline_accuracy)


# Create confusion matrix visualization
ConfusionMatrixDisplay.from_estimator(
    model,
    X_test,
    y_test
)

plt.title("Student Outcome Confusion Matrix")
plt.show()


# Create accuracy vs. baseline visualization
model_names = ["Logistic Regression", "Majority Baseline"]
accuracy_values = [accuracy, baseline_accuracy]

bars = plt.bar(model_names, accuracy_values)

plt.bar_label(
    bars,
    labels=[f"{value:.1%}" for value in accuracy_values]
)

plt.ylabel("Accuracy")
plt.title("Accuracy vs. Baseline Accuracy")
plt.ylim(0, 1)
plt.show()
