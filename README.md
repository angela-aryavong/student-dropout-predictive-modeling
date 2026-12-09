# Student Dropout Predictive Modeling

Python machine learning project analyzing academic and financial factors associated with student outcomes and predicting whether students will drop out, remain enrolled, or graduate.

## Project Overview

This project analyzed 4,424 student records from the UCI Machine Learning Repository's **Predict Students' Dropout and Academic Success** dataset. The analysis examined academic performance, tuition status, scholarships, and other student characteristics to understand better patterns associated with college dropout.

The project combined exploratory analysis with predictive modeling to identify students at greater risk of dropping out.

## My Contribution — Predictive Modeling & Integration

This was a four-person group project for CIS 404: Programming for Analytics & AI in Business at Arizona State University.

My individual responsibilities focused on predictive modeling and final project integration. I:

- Developed and evaluated a multiclass logistic regression model
- Used 12 academic, financial, and student-status predictors
- Prepared categorical variables using dummy/one-hot encoding
- Standardized predictors before model training
- Used an 80/20 stratified train-test split
- Evaluated performance using accuracy, precision, recall, F1 score, and a confusion matrix
- Compared model performance against a majority-class baseline
- Interpreted model strengths, weaknesses, and limitations
- Integrated team findings into the overall conclusions and final deliverables

## Model Performance

| Metric | Result |
|---|---:|
| Logistic Regression Accuracy | 73.2% |
| Majority-Class Baseline | 49.9% |
| Dropout Recall | 70% |
| Enrolled Recall | 24% |
| Graduate Recall | 93% |


The logistic regression model substantially outperformed the majority-class baseline. It performed particularly well when identifying students who dropped out.

The primary limitation was the difficulty of  identifying students who remained enrolled, with recall of only 24%.

### Accuracy vs. Baseline

![Logistic Regression Accuracy vs. Majority-Class Baseline](accuracy_vs_baseline.png)

### Confusion Matrix

![Student Outcome Confusion Matrix](confusion_matrix.png)

## Business Insights

The analysis suggests that combining academic, financial, and student-status information can provide useful signals for identifying students who may need additional support.

Rather than using the model as an automated decision-making system, its predictions could potentially support early-warning efforts by helping universities identify students who may benefit from academic or financial outreach.

## Technologies & Methods

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Logistic Regression
- Data Cleaning
- One-Hot Encoding
- Feature Standardization
- Train-Test Splitting
- Classification Metrics
- Confusion Matrix
- Predictive Modeling

## Dataset

**Source:** UCI Machine Learning Repository — Predict Students' Dropout and Academic Success

- 4,424 student records
- 36 predictor variables
- 3 outcome classes: Dropout, Enrolled, Graduate
- Academic, financial, demographic, and enrollment-related variables

## Key Takeaway

The model achieved **73.2% accuracy compared with a 49.9% majority-class baseline** and identified **70% of students who actually dropped out**. The results demonstrate the potential of predictive analytics to support student-retention efforts while also highlighting the importance of evaluating class-level performance rather than relying on overall accuracy alone.

## Project Context

**Course:** CIS 404 — Programming for Analytics & AI in Business  
**Institution:** Arizona State University, W. P. Carey School of Business  
**Project Type:** Group Analytics & Machine Learning Project  
**Individual Focus:** Predictive Modeling & Integration
