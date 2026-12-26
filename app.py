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
            embarked = st.selectbox("Port of Embarkation", ['S', 'C', 'Q'])

        submitted = st.form_submit_button("Predict Survival", use_container_width=True)



    if submitted:
        family_size = sibsp + parch + 1
        is_alone = int(family_size == 1)
        is_male = int(sex == "Male")

        embarked_c = int(embarked == "C")
        embarked_q = int(embarked == "Q")
        embarked_s = int(embarked == "S")

        passenger_data = pd.DataFrame({
        'Pclass': [pclass],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'FamilySize': [family_size],
        'IsAlone': [is_alone],
        'Is_male': [is_male],
        'Embarked_C': [int(embarked == 'C')],
        'Embarked_Q': [int(embarked == 'Q')],
        'Embarked_S': [int(embarked == 'S')]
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

# ==========================================
# EDA INSIGHTS
# ==========================================

elif page == "EDA Insights":

    # Load dataset
    eda_df = pd.read_csv(
        os.path.join(DATA_DIR, "titanic_cleaned_data.csv")
    )

    # Feature engineering (if not already available)
    if "FamilySize" not in eda_df.columns:
        eda_df["FamilySize"] = (
            eda_df["SibSp"] + eda_df["Parch"] + 1
        )

    if "IsAlone" not in eda_df.columns:
        eda_df["IsAlone"] = (
            eda_df["FamilySize"] == 1
        ).astype(int)

    # ------------------------------------------
    # PAGE HEADER
    # ------------------------------------------

    st.title("Exploratory Data Analysis")
    st.write(
        "Explore the patterns, trends, and factors associated "
        "with passenger survival aboard the Titanic."
    )

    st.divider()

    # ------------------------------------------
    # KEY PERFORMANCE INDICATORS
    # ------------------------------------------

    total_passengers = len(eda_df)
    survivors = (eda_df["Survived"] == 1).sum()
    non_survivors = (eda_df["Survived"] == 0).sum()

    survival_rate = (
        survivors / total_passengers * 100
    )

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Passengers", f"{total_passengers:,}")
    col2.metric("Survivors", f"{survivors:,}")
    col3.metric("Non-Survivors", f"{non_survivors:,}")
    col4.metric("Survival Rate", f"{survival_rate:.2f}%")

    st.divider()

    # ------------------------------------------
    # SURVIVAL ANALYSIS
    # ------------------------------------------

    st.subheader("Survival Analysis")

    col1, col2 = st.columns(2)

    # Survival by Gender
    with col1:

        gender_df = (
            eda_df.groupby("Sex")["Survived"]
            .mean()
            .reset_index()
        )

        gender_df["Survival Rate"] *= 100

        fig_gender = px.bar(
            gender_df,
            x="Sex",
            y="Survival Rate",
            color="Sex",
            text_auto=".1f",
            title="Survival Rate by Gender",
            color_discrete_map={
                "male": "#3498DB",
                "female": "#E91E63"
            },
            labels={
                "Survival Rate": "Survival Rate (%)"
            }
        )

        fig_gender.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(
            fig_gender,
            use_container_width=True
        )

    # Survival by Passenger Class
    with col2:

        class_df = (
            eda_df.groupby("Pclass")["Survived"]
            .mean()
            .reset_index()
        )

        class_df["Survival Rate"] *= 100

        fig_class = px.bar(
            class_df,
            x="Pclass",
            y="Survival Rate",
            color="Pclass",
            text_auto=".1f",
            title="Survival Rate by Passenger Class",
            color_discrete_sequence=px.colors.sequential.Teal,
            labels={
                "Pclass": "Passenger Class",
                "Survival Rate": "Survival Rate (%)"
            }
        )

        fig_class.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(
            fig_class,
            use_container_width=True
        )

    st.divider()

    # ------------------------------------------
    # AGE AND FARE ANALYSIS
    # ------------------------------------------

    st.subheader("Age & Fare Analysis")

    col1, col2 = st.columns(2)

    # Age Distribution
    with col1:

        fig_age = px.histogram(
            eda_df.dropna(subset=["Age"]),
            x="Age",
            color="Survived",
            nbins=30,
            barmode="overlay",
            opacity=0.7,
            title="Age Distribution by Survival",
            color_discrete_map={
                0: "#E74C3C",
                1: "#2ECC71"
            },
            labels={
                "Survived": "Survival Status",
                "Age": "Passenger Age"
            }
        )

        fig_age.update_layout(
            template="plotly_white",
            legend_title_text="Survival"
        )

        st.plotly_chart(
            fig_age,
            use_container_width=True
        )

    # Fare Distribution
    with col2:

        fig_fare = px.histogram(
            eda_df,
            x="Fare",
            nbins=40,
            title="Passenger Fare Distribution",
            color_discrete_sequence=["#8E44AD"],
            labels={
                "Fare": "Ticket Fare"
            }
        )

        fig_fare.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig_fare,
            use_container_width=True
        )

    st.divider()

    # ------------------------------------------
    # EMBARKATION AND FAMILY ANALYSIS
    # ------------------------------------------

    st.subheader("Embarkation & Family Analysis")

    col1, col2 = st.columns(2)

    # Survival by Embarkation Port
    with col1:

        embarked_df = (
            eda_df.dropna(subset=["Embarked"])
            .groupby("Embarked")["Survived"]
            .mean()
            .reset_index()
        )

        embarked_df["Survival Rate"] *= 100

        fig_embarked = px.bar(
            embarked_df,
            x="Embarked",
            y="Survival Rate",
            color="Embarked",
            text_auto=".1f",
            title="Survival Rate by Embarkation Port",
            labels={
                "Embarked": "Embarkation Port",
                "Survival Rate": "Survival Rate (%)"
            }
        )

        fig_embarked.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(
            fig_embarked,
            use_container_width=True
        )

    # Survival by Family Size
    with col2:

        family_df = (
            eda_df.groupby("FamilySize")["Survived"]
            .mean()
            .reset_index()
        )

        family_df["Survival Rate"] *= 100

        fig_family = px.bar(
            family_df,
            x="FamilySize",
            y="Survival Rate",
            title="Survival Rate by Family Size",
            text_auto=".1f",
            color="Survival Rate",
            color_continuous_scale="Teal",
            labels={
                "FamilySize": "Family Size",
                "Survival Rate": "Survival Rate (%)"
            }
        )

        fig_family.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig_family,
            use_container_width=True
        )

    st.divider()

    # ------------------------------------------
    # KEY OBSERVATIONS
    # ------------------------------------------

    st.subheader("Key EDA Observations")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):
            st.markdown("**1. Gender**")
            st.write(
                "Female passengers had significantly higher "
                "survival rates than male passengers."
            )

        with st.container(border=True):
            st.markdown("**2. Passenger Class**")
            st.write(
                "First-class passengers generally had better "
                "survival outcomes than second- and third-class "
                "passengers."
            )

        with st.container(border=True):
            st.markdown("**3. Age**")
            st.write(
                "The age distribution was concentrated around "
                "young adults, particularly between 25 and 30."
            )

    with col2:

        with st.container(border=True):
            st.markdown("**4. Fare**")
            st.write(
                "Fare distribution was right-skewed, with most "
                "passengers paying relatively low fares."
            )

        with st.container(border=True):
            st.markdown("**5. Embarkation**")
            st.write(
                "Survival rates varied across embarkation ports, "
                "indicating differences in passenger groups."
            )

        with st.container(border=True):
            st.markdown("**6. Family Size**")
            st.write(
                "FamilySize and IsAlone were engineered to "
                "represent family relationships and travelling "
                "alone."
            )

    st.divider()

    # ------------------------------------------
    # FINAL EDA CONCLUSION
    # ------------------------------------------

    st.subheader("Final EDA Conclusion")

    with st.container(border=True):

        st.markdown("### What Did We Discover?")

        st.write(
            "The Exploratory Data Analysis revealed several "
            "important patterns associated with passenger survival."
        )

        st.write(
            "Gender and passenger class showed particularly "
            "noticeable differences in survival outcomes. Age, "
            "fare, embarkation port, and family size also provided "
            "useful information about passenger characteristics."
        )

        st.write(
            "Based on these observations, additional features "
            "such as FamilySize and IsAlone were created during "
            "feature engineering to capture family relationships."
        )

        st.write(
            "These findings helped guide data preprocessing, "
            "feature engineering, and the comparison of multiple "
            "classification algorithms."
        )

        st.success(
            "Key Takeaway: EDA provided the foundation for "
            "understanding the Titanic dataset and developing "
            "a machine learning model for survival prediction."
        )

    st.caption(
        "Note: These observations represent associations in the "
        "dataset and should not be interpreted as proof of causation."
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