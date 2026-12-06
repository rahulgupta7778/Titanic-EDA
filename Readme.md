# Titanic Survival Prediction

An end-to-end Machine Learning project that explores the Titanic passenger dataset, performs exploratory data analysis, compares multiple classification algorithms, and develops a survival prediction application using Streamlit.

The project uses a tuned Gradient Boosting Classifier to predict whether a passenger would have survived the Titanic disaster based on passenger information.

## Project Overview

The primary objective of this project is to analyze the factors that influenced passenger survival and build a Machine Learning model capable of predicting survival outcomes.

The project covers the complete Machine Learning workflow:

- Exploratory Data Analysis (EDA)
- Data Cleaning and Preprocessing
- Feature Engineering
- Model Training and Comparison
- Hyperparameter Tuning
- Model Evaluation
- Model Saving and Deployment through Streamlit

## Live Application

**Try the Titanic Survival Prediction Application:**

[Launch Streamlit App](https://titanic-survival-prediction-after-eda.streamlit.app)

Explore passenger survival predictions, model analytics, dataset visualizations, and downloadable datasets through the interactive application.

## Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation and analysis
- **NumPy** – Numerical computations
- **Matplotlib & Seaborn** – Data visualization
- **Scikit-learn** – Machine Learning algorithms and evaluation
- **Joblib** – Saving and loading the trained model
- **Streamlit** – Interactive web application
- **Plotly** – Interactive visualizations
- **Jupyter Notebook** – EDA and model development

## Project Structure

```text
Titanic Dataset EDA/
│
├── Datasets/
│   ├── original_dataset.csv
│   ├── titanic_cleaned_data.csv
│   ├── X_test.csv
│   └── X_train.csv
│
├── app.py
├── titanic_model.pkl
├── titanic-dataset-eda.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
└── .venv/                 # Local virtual environment (not uploaded)
```

## Dataset Description

The project uses the Titanic dataset containing passenger information such as age, gender, passenger class, fare, family relationships, and survival status.

Four dataset files are included:

| File | Description |
|---|---|
| `original_dataset.csv` | Original Titanic dataset |
| `titanic_cleaned_data.csv` | Cleaned and preprocessed dataset |
| `X_train.csv` | Features used for model training |
| `X_test.csv` | Features used for model testing |

## Exploratory Data Analysis

Exploratory Data Analysis was performed to understand passenger characteristics and identify patterns associated with survival.

Some of the important aspects explored include:

- Survival distribution
- Survival based on gender
- Survival based on passenger class
- Age and fare distributions
- Embarkation port analysis
- Family size and survival patterns
- Relationships between numerical and categorical features

## Data Preprocessing and Feature Engineering

The following preprocessing operations were performed:

- Handling missing values
- Removing unnecessary columns
- Encoding categorical variables
- Creating `FamilySize` using `SibSp` and `Parch`
- Creating `IsAlone` to identify passengers travelling alone
- Creating `Is_male` to represent passenger gender numerically
- Applying one-hot encoding to the `Embarked` column
- Splitting the dataset into training and testing sets using an 80:20 ratio

## Machine Learning Models

Seven classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. K-Nearest Neighbors (KNN)
6. Naive Bayes
7. Gradient Boosting

After comparing model performance and performing hyperparameter tuning, Gradient Boosting was selected as the final model.

### Final Model: Gradient Boosting Classifier

The selected model was tuned using GridSearchCV.

**Best Hyperparameters:**

| Parameter | Value |
|---|---:|
| Learning Rate | 0.05 |
| Maximum Depth | 4 |
| Minimum Samples Leaf | 2 |
| Minimum Samples Split | 2 |
| Number of Estimators | 200 |
| Random State | 42 |

## Model Performance

The final tuned Gradient Boosting model achieved the following results:

| Metric | Score |
|---|---:|
| Best Cross-Validation Accuracy | 83.15% |
| Test Accuracy | 81.56% |
| Survival Precision | 82% |
| Survival Recall | 67% |
| Survival F1-Score | 74% |

**Confusion Matrix:**

| | Predicted Not Survived | Predicted Survived |
|---|---:|---:|
| Actual Not Survived | 100 | 10 |
| Actual Survived | 23 | 46 |

## Streamlit Application

The trained model is integrated into an interactive Streamlit application.

The application provides the following sections:

### 1. Overview
Provides a summary of the Titanic dataset and project highlights.

### 2. Survival Prediction
Allows users to enter passenger details and receive a predicted survival outcome.

### 3. Model Analytics
Displays model performance metrics, confusion matrix, feature importance, and model configuration.

### 4. Dataset Explorer
Allows users to explore the original, cleaned, training, and testing datasets.

### 5. Downloads
Provides downloadable CSV files for all four datasets.

## How to Run the Project Locally

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### Step 2: Navigate to the Project Directory

```bash
cd "Titanic Dataset EDA"
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your default browser.

## Jupyter Notebook

The `titanic-dataset-eda.ipynb` notebook contains the complete data analysis and Machine Learning development workflow, including:

- Data exploration and visualization
- Data cleaning and preprocessing
- Feature engineering
- Model comparison
- Hyperparameter tuning
- Final model evaluation

## Future Improvements

- Experiment with additional feature engineering techniques.
- Improve the recall of the survival class.
- Explore additional ensemble learning algorithms.
- Enhance prediction reliability through further evaluation.

## Author

**Rahul Gupta**

---

*This project was developed for learning and demonstrating practical applications of Data Analysis and Machine Learning.*