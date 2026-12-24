
import streamlit as st
import pandas as pd
import pickle
import os
from huggingface_hub import hf_hub_download

# Page Configuration
st.set_page_config(
    page_title="Multi-Disease Risk Prediction",
    page_icon="🏥",
    layout="wide"
)

# Hugging Face Repository
HF_REPO_ID = "alihaider115/Multi-Disease-Risk-Prediction-Models"

# Disease Category Meanings
disease_meanings = {
    'N': 'Normal (No Disease)',
    'DI': 'Diabetes',
    'HT': 'Hypertension',
    'HY': 'Hyperlipidemia',
    'DI_HY': 'Diabetes + Hyperlipidemia',
    'DI_HT': 'Diabetes + Hypertension',
    'HT_HY': 'Hypertension + Hyperlipidemia',
    'DI_HT_HY': 'Diabetes + Hypertension + Hyperlipidemia'
}


# Download and Load Model Files
@st.cache_resource
def load_files():

    files = [
        'best_model.pkl',
        'label_encoder.pkl',
        'scaler.pkl',
        'feature_columns.pkl',
        'best_model_name.pkl',
        'input_metadata.pkl'
    ]

    loaded_files = {}

    for filename in files:

        file_path = hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            repo_type="model"
        )

        with open(file_path, 'rb') as file:
            loaded_files[filename] = pickle.load(file)

    return loaded_files


# Load Model
try:

    files = load_files()

    model = files['best_model.pkl']
    encoder = files['label_encoder.pkl']
    scaler = files['scaler.pkl']
    feature_columns = files['feature_columns.pkl']
    best_model_name = files['best_model_name.pkl']
    metadata = files['input_metadata.pkl']

except Exception as e:

    st.error(f"Unable to load model files: {e}")
    st.stop()


# Sidebar
st.sidebar.title("🏥 Disease Prediction")

st.sidebar.write("Multi-Disease Risk Prediction System")

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.success(best_model_name)


# Model Accuracy
try:

    accuracy_df = pd.read_csv('output/model_accuracy.csv')

    best_accuracy = accuracy_df.loc[
        accuracy_df['Model'] == best_model_name,
        'Accuracy'
    ].iloc[0]

    st.sidebar.metric(
        "Model Accuracy",
        f"{best_accuracy:.2f}%"
    )

except Exception:
    pass


st.sidebar.divider()

st.sidebar.info(
    "This application predicts disease categories "
    "using machine learning."
)


# Main Page
st.title("🏥 Multi-Disease Risk Prediction System")

st.write(
    "Enter patient health information below to predict "
    "the possible disease category."
)

st.divider()


# Patient Input Form
st.subheader("Patient Health Information")

input_data = {}

with st.form("prediction_form"):

    columns = st.columns(2)

    for i, col in enumerate(metadata['input_columns']):

        with columns[i % 2]:

            label = col.replace('_', ' ').title()

            if col in metadata['categorical_options']:

                options = metadata['categorical_options'][col]

                input_data[col] = st.selectbox(
                    label,
                    options
                )

            else:

                default_value = metadata['fill_values'].get(col, 0)

                if pd.isna(default_value):
                    default_value = 0

                input_data[col] = st.number_input(
                    label,
                    value=float(default_value)
                )

    submitted = st.form_submit_button(
        "Predict Disease",
        use_container_width=True
    )


# Prediction
if submitted:

    input_df = pd.DataFrame([input_data])

    # Convert categorical features
    input_df = pd.get_dummies(input_df)

    # Match training features
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Scale input if required
    if best_model_name in ['KNN', 'Logistic Regression']:

        input_df = scaler.transform(input_df)

    # Make Prediction
    prediction = model.predict(input_df)

    predicted_class = encoder.inverse_transform(prediction)[0]

    disease_name = disease_meanings.get(
        predicted_class,
        predicted_class
    )

    st.divider()

    st.subheader("Prediction Result")

    st.success(f"Predicted Disease: {disease_name}")

    st.write(f"**Category Code:** {predicted_class}")


    # Prediction Probabilities
    if hasattr(model, 'predict_proba'):

        probabilities = model.predict_proba(input_df)[0]

        probability_df = pd.DataFrame({
            'Category Code': encoder.classes_,
            'Disease Category': [
                disease_meanings.get(code, code)
                for code in encoder.classes_
            ],
            'Probability (%)': probabilities * 100
        })

        probability_df = probability_df.sort_values(
            by='Probability (%)',
            ascending=False
        )

        st.subheader("Prediction Probabilities")

        st.bar_chart(
            probability_df.set_index('Disease Category')[
                'Probability (%)'
            ]
        )

        st.dataframe(
            probability_df.style.format({
                'Probability (%)': '{:.2f}%'
            }),
            use_container_width=True,
            hide_index=True
        )


# Model Performance
st.divider()

st.subheader("Model Performance")

try:

    accuracy_df = pd.read_csv('output/model_accuracy.csv')

    st.bar_chart(
        accuracy_df.set_index('Model')
    )

    st.dataframe(
        accuracy_df,
        use_container_width=True,
        hide_index=True
    )

except Exception:

    st.warning("Model accuracy information is unavailable.")


# Confusion Matrix
if os.path.exists('output/confusion_matrix.png'):

    st.subheader("Confusion Matrix")

    st.image(
        'output/confusion_matrix.png',
        use_container_width=True
    )


# Classification Report
if os.path.exists('output/classification_report.txt'):

    with st.expander("View Classification Report"):

        with open('output/classification_report.txt', 'r') as file:

            st.text(file.read())


# Disease Categories
st.divider()

st.subheader("Disease Categories")

category_df = pd.DataFrame({
    'Category Code': list(disease_meanings.keys()),
    'Disease Meaning': list(disease_meanings.values())
})

st.dataframe(
    category_df,
    use_container_width=True,
    hide_index=True
)


# Footer
st.divider()

st.caption(
    "Multi-Disease Risk Prediction System | Machine Learning Project"
)
