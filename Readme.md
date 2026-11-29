# Titanic Dataset – Exploratory Data Analysis (EDA)

## Project Overview

This project focuses on performing Exploratory Data Analysis (EDA) on the Titanic passenger dataset to understand the factors associated with passenger survival.

The analysis explores passenger demographics, ticket information, family relationships, passenger classes, and survival patterns using Python's data analysis and visualization libraries.

The primary objective is to extract meaningful insights from the dataset and understand how different features relate to survival.

## Objectives

- Understand the structure and characteristics of the dataset.
- Identify and handle missing values.
- Explore numerical and categorical variables.
- Analyze relationships between different features.
- Investigate survival patterns across passenger groups.
- Identify outliers and unusual observations.
- Perform feature engineering to prepare for future machine learning tasks.

## Project Structure

```text
Titanic-EDA/
│
├── titanic-dataset-eda.ipynb
├── Titanic-Dataset.csv
├── requirements.txt
├── .gitignore
└── Readme.md
```

## Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical operations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Jupyter Notebook** – Interactive analysis

## Analysis Performed

The notebook covers the following areas:

1. Data loading and initial inspection
2. Dataset structure and statistical summaries
3. Missing value analysis
4. Duplicate value detection
5. Univariate analysis
6. Categorical feature analysis
7. Bivariate analysis
8. Multivariate analysis
9. Correlation analysis
10. Feature engineering
11. Outlier detection
12. Survival analysis
13. Final observations and conclusions

## Key Findings

Some important observations from the analysis include:

- **Gender:** Female passengers had a considerably higher survival rate than male passengers.
- **Passenger Class:** First-class passengers had a higher survival rate than passengers in second and third class.
- **Age:** Age distributions differed between survivors and non-survivors, although the relationship requires further group-wise analysis.
- **Fare:** Passengers who paid higher fares generally showed better survival outcomes, although fare and passenger class are closely related.
- **Embarkation:** Passengers who embarked at Cherbourg had a higher observed survival rate than those embarking at Southampton or Queenstown.
- **Family Size:** Family-related features revealed patterns worth investigating further.
- **Outliers:** Features such as Fare, Age, SibSp, and Parch contain unusual observations that require careful investigation rather than automatic removal.

## Feature Engineering

The analysis also explores creating additional features, including:

- **FamilySize:** Total number of family members travelling with a passenger, including the passenger.
- **IsAlone:** Indicates whether a passenger had any listed siblings, spouses, parents, or children aboard.

These features may provide additional information for future predictive modelling.

## Future Scope

This project currently focuses on Exploratory Data Analysis.

The next stage will involve:

- Categorical encoding
- Feature selection
- Model training
- Model evaluation
- Titanic survival prediction using Machine Learning algorithms

## Dataset

The dataset used in this project is the Titanic passenger dataset, commonly used for learning data analysis and machine learning.

It contains passenger information such as age, gender, passenger class, fare, family relationships, embarkation port, and survival status.

## Author

**Rahul Gupta**