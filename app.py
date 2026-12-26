import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Datasets")

model = joblib.load("titanic_model.pkl")
st.set_page_config(page_title="Titanic Survival Predictor", layout='wide')

st.sidebar.title("Titanic ML")
st.sidebar.caption("Survival Prediction System")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Survival Prediction",
        "Model Analytics",
        "EDA Insights",
        "Dataset Explorer",
        "Downloads"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")
st.sidebar.success("Gradient Boosting Classifier")
st.sidebar.metric("Test Accuracy", "81.56%")
st.sidebar.metric("CV Accuracy", "83.15%")

st.sidebar.divider()
st.sidebar.caption("Titanic Survival Prediction | ML Project")



if page == "Overview":

    st.title("Titanic Survival Prediction")
    st.markdown(
        "An interactive Machine Learning application "
        "that predicts passenger survival using a tuned "
        "Gradient Boosting Classifier."
    )

    st.divider()

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Passengers", "891")
    col2.metric("Training Samples", "712")
    col3.metric("Testing Samples", "179")
    col4.metric("Input Features", "11")

    st.divider()

    st.subheader("Survival Distribution")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            names=["Did Not Survive", "Survived"],
            values=[549, 342],
            hole=0.5,
            title="Passenger Survival Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Project Highlights")

        st.markdown("""
        - Machine Learning-based survival prediction.
        - Gradient Boosting Classifier.
        - Hyperparameter optimization using GridSearchCV.
        - Feature engineering and data preprocessing.
        - Probability-based prediction.
        - Interactive passenger input system.
        """)

    st.divider()

    st.subheader("Final Model")

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "Gradient Boosting")
    col2.metric("Test Accuracy", "81.56%")
    col3.metric("Best CV Score", "83.15%")

if page == "Survival Prediction" :
    st.title('Titanic Survival Predictor')
    st.write("Explore the titanic passenger survival prediction using our trained Machine Learning Model")
    st.divider()
    st.subheader("Passenger Information")
    with st.form("passenger_form"):
        col1, col2 = st.columns(2)
        with col1: 
            pclass = st.selectbox("Passenger Class", [1,2,3])
            sex = st.selectbox("Sex", ["Male", "Female"])
            age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
            sibsp = st.number_input("Siblings / Spouses Aboard", min_value=0, max_value=10, value=0)

        with col2:
            parch = st.number_input("Parents / Children Aboard", min_value=0, max_value=10, value=0)
            fare = st.number_input("Ticket Fare", min_value=0.0, value=30.0)
            embarked = st.selectbox("Port of Embarkation", ['Southampton', 'Cherbourg', ' Queenstown'])

        submitted = st.form_submit_button("Predict Survival", use_container_width=True)



    if submitted:
        family_size = sibsp + parch + 1
        is_alone = int(family_size == 1)
        is_male = int(sex == "Male")

        embarked_c = int(embarked == "Cherbourg")
        embarked_q = int(embarked == " Queenstown")
        embarked_s = int(embarked == "Southampton")

        passenger_data = pd.DataFrame({
        'Pclass': [pclass],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'FamilySize': [family_size],
        'IsAlone': [is_alone],
        'Is_male': [is_male],
        'Embarked_C': [int(embarked == 'Cherbourg')],
        'Embarked_Q': [int(embarked == ' Queenstown')],
        'Embarked_S': [int(embarked == 'Southampton')]
    })

        passenger_data = passenger_data[model.feature_names_in_]
        prediction = model.predict(passenger_data)[0]
        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("The model predicts that this passenger would have survived!")
        else:
            st.error("The model predicts that this passenger would not have survived.")

        probabilities = model.predict_proba(passenger_data)[0]
        st.write(f"Survical probability: **{probabilities[1] * 100:.2f}%**")
        st.progress(float(probabilities[1]))

        st.subheader("Prediction Probabilities")

        col1, col2 = st.columns(2)

        col1.metric(
            "Survival Probability",
            f"{probabilities[1] * 100:.2f}%"
        )

        col2.metric(
            "Non-Survival Probability",
            f"{probabilities[0] * 100:.2f}%"
        )

        prob_df = pd.DataFrame({
            "Outcome": ["Did Not Survive", "Survived"],
            "Probability": [
                probabilities[0],
                probabilities[1]
            ]
        })

        fig = px.bar(
            prob_df,
            x="Outcome",
            y="Probability",
            color="Outcome",
            text_auto=".1%"
        )

        st.plotly_chart(fig, use_container_width=True)

elif page == "Model Analytics":

    st.title("Model Performance & Analytics")

    st.markdown(
        "Explore the performance, training configuration "
        "and feature importance of the final model."
    )

    st.divider()

    # Performance metrics

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "81.56%")
    col2.metric("Precision", "82%")
    col3.metric("Recall", "67%")
    col4.metric("F1 Score", "74%")

    st.divider()

    # Confusion Matrix

    st.subheader("Confusion Matrix")

    cm = np.array([
        [100, 10],
        [23, 46]
    ])

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted: Did Not Survive", "Predicted: Survived"],
        y=["Actual: Did Not Survive", "Actual: Survived"],
        color_continuous_scale="Blues",
        aspect="auto"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Rows represent actual classes; columns represent predicted classes."
    )

    st.divider()

    # Feature Importance

    st.subheader("Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Features Influencing Model Predictions",
        text_auto=".3f"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Training Configuration

    st.subheader("Model Training Configuration")

    training_info = pd.DataFrame({
        "Parameter": [
            "Algorithm",
            "Learning Rate",
            "Number of Estimators",
            "Maximum Depth",
            "Minimum Samples per Leaf",
            "Minimum Samples per Split",
            "Training Samples",
            "Testing Samples",
            "Cross Validation Score"
        ],

        "Value": [
            "Gradient Boosting Classifier",
            "0.05",
            "200",
            "4",
            "2",
            "2",
            "712",
            "179",
            "83.15%"
        ]
    })

    st.dataframe(
        training_info,
        use_container_width=True,
        hide_index=True
    )


elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    st.markdown(
        "Explore the original, cleaned, training and testing "
        "datasets used in the Titanic Survival Prediction project."
    )

    st.divider()

    # Available datasets
    dataset_options = {
        "Original Dataset": "original_dataset.csv",
        "Cleaned Dataset": "titanic_cleaned_data.csv",
        "Training Dataset": "X_train.csv",
        "Testing Dataset": "X_test.csv"
    }

    # Dataset selection
    selected_dataset = st.radio(
        "Select Dataset",
        list(dataset_options.keys()),
        horizontal=True
    )

    st.divider()

    # Load selected dataset
    filename = dataset_options[selected_dataset]
    filepath = os.path.join(DATA_DIR, filename)

    if os.path.exists(filepath):

        df = pd.read_csv(filepath)

        # Dataset heading
        st.subheader(selected_dataset)

        # Dataset metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            f"{df.shape[0]:,}"
        )

        col2.metric(
            "Total Columns",
            df.shape[1]
        )

        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        st.divider()

        # Dataset preview
        st.subheader("Dataset Preview")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # Column information
        with st.expander("Column Information"):

            column_info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isnull().sum().values,
                "Unique Values": df.nunique().values
            })

            st.dataframe(
                column_info,
                use_container_width=True,
                hide_index=True
            )

        # Statistical summary
        with st.expander("Statistical Summary"):

            st.dataframe(
                df.describe(include="all").T,
                use_container_width=True
            )

        st.divider()

        # Dataset download
        st.subheader("Export Dataset")

        st.download_button(
            label="⬇ Download Dataset",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=filename,
            mime="text/csv"
        )

    else:

        st.error(
            f"Dataset file not found: {filepath}"
        )

        st.info(
            "Make sure the required CSV file exists "
            "inside your datasets folder."
        )

elif page == "EDA Insights":

    st.title("Exploratory Data Analysis")
    
    st.markdown(
        "Explore the important observations and patterns "
        "identified during the Exploratory Data Analysis of the Titanic dataset."
    )

    st.divider()

    st.subheader("Key Dataset Statistics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Passengers", "891")
    col2.metric("Survived", "342")
    col3.metric("Did Not Survive", "549")
    col4.metric("Survival Rate", "38.38%")

    st.divider()

    st.subheader("Key EDA Observations")

    with st.expander("1. Gender and Survival", expanded=True):

        st.markdown("""
        - Female passengers had a considerably higher survival rate
          than male passengers.
        - Gender emerged as one of the most important variables
          associated with passenger survival.
        """)

    with st.expander("2. Passenger Class and Survival"):

        st.markdown("""
        - First-class passengers generally had better survival chances
          than passengers travelling in second and third class.
        - Passenger class showed a noticeable relationship with survival.
        """)

    with st.expander("3. Age Distribution"):

        st.markdown("""
        - Most passengers were concentrated around the 25–30 age range.
        - Very few passengers were older than 65.
        - The age distribution showed differences in survival outcomes
          across age groups.
        - Older passengers, particularly those in the 50–80 age range,
          showed more non-survivors in the analysis.
        """)

    with st.expander("4. Fare Analysis"):

        st.markdown("""
        - Fare distribution was right-skewed, with most passengers
          paying fares below 50.
        - Average fare varied considerably across passenger classes.
        - First-class passengers paid substantially higher fares
          than second- and third-class passengers.
        - Higher fares did not universally guarantee survival.
        """)

    with st.expander("5. Embarkation Port"):

        st.markdown("""
        - Southampton (S) had the highest number of passengers.
        - Cherbourg (C) and Queenstown (Q) had fewer passengers.
        - Survival patterns varied across embarkation ports.
        """)

    with st.expander("6. Family Size and Travelling Alone"):

        st.markdown("""
        - Family size was explored using the SibSp and Parch variables.
        - The FamilySize feature was created to represent the total
          number of family members travelling together.
        - IsAlone was introduced to identify passengers travelling alone.
        """)

    st.divider()

    st.subheader("Overall EDA Conclusion")

    st.markdown("""
    The Exploratory Data Analysis revealed several important patterns
    associated with passenger survival aboard the Titanic.

    Gender and passenger class showed particularly noticeable
    relationships with survival. Age, fare, embarkation port, and
    family-related features also provided useful insights into
    passenger characteristics and survival patterns.

    These observations helped guide the data preprocessing and
    feature engineering stages. Features such as FamilySize,
    IsAlone, and Is_male were created to provide additional
    information to the machine learning algorithms.

    The insights obtained during EDA formed the foundation for
    subsequent model development, comparison, and evaluation.
    """)

    st.info(
        "EDA observations describe patterns and associations "
        "in the dataset; they do not establish causal relationships."
    )


elif page == "Downloads":

    st.title("Download Datasets")

    st.markdown(
        "Download the datasets used in the Titanic Survival Prediction project."
    )

    st.divider()


    download_files = {
        "Original Dataset": "original_dataset.csv",
        "Cleaned Dataset": "titanic_cleaned_data.csv",
        "Training Dataset (X_train)": "X_train.csv",
        "Testing Dataset (X_test)": "X_test.csv"
    }

    for title, filename in download_files.items():

        filepath = os.path.join(DATA_DIR, filename)

        if os.path.exists(filepath):

            df = pd.read_csv(filepath)

            col1, col2 = st.columns([3, 1])

            with col1:
                st.subheader(title)
                st.caption(
                    f"{df.shape[0]:,} records • {df.shape[1]} columns"
                )

            with col2:
                st.download_button(
                    label="⬇️ Download CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name=filename,
                    mime="text/csv",
                    key=filename
                )

            st.divider()

        else:
            st.warning(f"{filename} not found in the datasets folder.")