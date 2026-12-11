
import streamlit as st
import pandas as pd
import joblib

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FoodInTime | Food Delivery Predictor",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F5F7FA;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #172D3B;
    min-width: 280px;
}

[data-testid="stSidebar"] > div:first-child {
    background-color: #172D3B;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Main heading */
.main-heading {
    text-align: center;
    color: #172D3B;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 5px;
}

.main-subheading {
    text-align: center;
    color: #64748B;
    font-size: 16px;
    margin-bottom: 25px;
}

/* Section headings */
.section-heading {
    color: #172D3B;
    font-size: 22px;
    font-weight: 750;
    padding-bottom: 10px;
    border-bottom: 2px solid #F4A261;
    margin-bottom: 18px;
}

/* Input section cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px;
}

/* Prediction result */
.result-card {
    background: linear-gradient(135deg, #172D3B, #294858);
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    color: #FFFFFF;
    font-size: 20px;
}

.result-value {
    color: #F4A261;
    font-size: 45px;
    font-weight: 800;
}

.result-caption {
    color: #E2E8F0;
    font-size: 14px;
}

/* Make input labels visible */
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stSlider label,
.stDateInput label {
    color: #1E293B !important;
    font-weight: 600 !important;
}

/* Make input text visible */
.stTextInput input,
.stNumberInput input,
.stSelectbox div,
.stDateInput input {
    color: #1E293B !important;
}
/* Numerical input values in white */
.stNumberInput input {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background-color: #1E293B !important;
}

/* Plus and minus buttons */
.stNumberInput button {
    color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. LOAD SAVED MODEL AND PREPROCESSING OBJECTS
# ==================================================

@st.cache_resource
def load_objects():

    model = joblib.load("best_rf_model.pkl")
    scaler = joblib.load("scaler.pkl")
    selector = joblib.load("selector.pkl")
    encoder = joblib.load("encoder.pkl")

    feature_columns = joblib.load("feature_columns.pkl")
    num_cols = joblib.load("num_cols.pkl")
    cat_cols = joblib.load("cat_cols.pkl")

    return (
        model,
        scaler,
        selector,
        encoder,
        feature_columns,
        num_cols,
        cat_cols
    )


try:
    (
        model,
        scaler,
        selector,
        encoder,
        feature_columns,
        num_cols,
        cat_cols
    ) = load_objects()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==================================================
# 4. LEFT SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        """
        <h1 style="color:#F4A261; text-align:center;">
            🍔 FoodInTime
        </h1>
        <p style="text-align:center; font-size:12px;">
            SMART FOOD DELIVERY PREDICTION
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("📌 About the App")

    st.write(
        "FoodInTime is a Machine Learning application "
        "that predicts estimated food delivery time "
        "based on order, restaurant, rider and delivery conditions."
    )

    st.divider()

    st.subheader("🤖 Model Information")

    st.write("**Algorithm:** Random Forest Regressor")
    st.write("**Problem Type:** Regression")
    st.write("**Dataset Size:** 50,000 records")
    st.write("**Selected Features:** 20")
    st.write("**Target:** Time_taken_min")

    st.divider()

    st.subheader("📊 Model Performance")

    st.metric("R² Score", "0.991419")
    st.metric("MAE", "2.56 minutes")
    st.metric("RMSE", "3.30 minutes")

    st.caption(
        "Metrics obtained on the held-out test dataset."
    )

    st.divider()

    st.subheader("🛠️ Technologies Used")

    st.write(
        "🐍 Python\n\n"
        "🐼 Pandas & NumPy\n\n"
        "🤖 Scikit-learn\n\n"
        "📊 Matplotlib & Seaborn\n\n"
        "🌐 Streamlit\n\n"
        "💾 Joblib"
    )

    st.divider()

    st.subheader("📂 Dataset Information")

    st.write(
        "The dataset contains 50,000 synthetic food "
        "delivery records with numerical and categorical "
        "features."
    )

    st.write(
        "**Input Features:** 22\n\n"
        "**Target Variable:** Delivery Time"
    )

    st.divider()

    st.caption(
        "Model performance on synthetic data does not "
        "guarantee real-world delivery accuracy."
    )

    st.markdown(
        "<p style='text-align:center; color:#F4A261;'>"
        "Made with ❤️ using Machine Learning"
        "</p>",
        unsafe_allow_html=True
    )


# ==================================================
# 5. MAIN PAGE HEADING
# ==================================================

st.markdown(
    """
    <div class="main-heading">
        🍔 Food Delivery Time Predictor
    </div>
    <div class="main-subheading">
        Estimate food delivery time using Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)

# Top information cards

info1, info2, info3 = st.columns(3)

with info1:
    st.info("📦 50,000 Dataset Records")

with info2:
    st.info("🤖 Tuned Random Forest")

with info3:
    st.info("📈 20 Selected Features")


st.write("")


# ==================================================
# 6. INPUT FORM
# NUMERICAL LEFT | CATEGORICAL RIGHT
# ==================================================

num_values = {}
cat_values = {}

with st.form("food_delivery_form"):

    left_section, right_section = st.columns(
        2,
        gap="large"
    )

    # ==============================================
    # LEFT SIDE - NUMERICAL FEATURES
    # ==============================================

    with left_section:

        with st.container(border=True):

            st.markdown(
                '<div class="section-heading">'
                '🔢 Numerical Features'
                '</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "Enter numerical order, restaurant and rider details."
            )

            num_subcol1, num_subcol2 = st.columns(2)

            for i, field in enumerate(num_cols):

                with [num_subcol1, num_subcol2][i % 2]:

                    if field == "Order_Hour":

                        num_values[field] = st.number_input(
                            "Order Hour",
                            min_value=0,
                            max_value=23,
                            value=12,
                            help="Enter order hour in 24-hour format."
                        )

                    elif field == "Order_Month":

                        num_values[field] = st.selectbox(
                            "Order Month",
                            options=list(range(1, 13)),
                            index=11
                        )

                    elif field in ["Is_Weekend", "Is_Festival"]:

                        label = field.replace("_", " ")

                        choice = st.selectbox(
                            label,
                            ["No", "Yes"],
                            key=field
                        )

                        num_values[field] = (
                            1 if choice == "Yes" else 0
                        )

                    elif field == "Rider_Experience_Years":

                        num_values[field] = st.number_input(
                            "Rider Experience (Years)",
                            min_value=0.0,
                            max_value=50.0,
                            value=3.0,
                            step=0.5
                        )

                    elif field in [
                        "Rider_Rating",
                        "Restaurant_Rating"
                    ]:

                        num_values[field] = st.number_input(
                            field.replace("_", " "),
                            min_value=1.0,
                            max_value=5.0,
                            value=4.0,
                            step=0.1
                        )

                    elif field == "Order_Items":

                        num_values[field] = st.number_input(
                            "Number of Order Items",
                            min_value=1,
                            max_value=50,
                            value=2
                        )

                    elif field == "Preparation_Time_Min":

                        num_values[field] = st.number_input(
                            "Preparation Time (Minutes)",
                            min_value=0.0,
                            max_value=300.0,
                            value=15.0,
                            step=1.0
                        )

                    elif field == "Road_Distance_km":

                        num_values[field] = st.number_input(
                            "Road Distance (km)",
                            min_value=0.1,
                            max_value=200.0,
                            value=8.0,
                            step=0.5
                        )

                    elif field == "Number_of_Signals":

                        num_values[field] = st.number_input(
                            "Number of Signals",
                            min_value=0,
                            max_value=100,
                            value=5
                        )

                    elif field == "Average_Speed_kmph":

                        num_values[field] = st.number_input(
                            "Average Speed (kmph)",
                            min_value=0.1,
                            max_value=150.0,
                            value=30.0,
                            step=0.5
                        )

                    else:

                        num_values[field] = st.number_input(
                            field.replace("_", " "),
                            value=1.0
                        )


    # ==============================================
    # RIGHT SIDE - CATEGORICAL FEATURES
    # ==============================================

    with right_section:

        with st.container(border=True):

            st.markdown(
                '<div class="section-heading">'
                '📋 Categorical Features'
                '</div>',
                unsafe_allow_html=True
            )

            st.caption(
                "Select restaurant, location and delivery conditions."
            )

            cat_subcol1, cat_subcol2 = st.columns(2)

            for i, field in enumerate(cat_cols):

                with [cat_subcol1, cat_subcol2][i % 2]:

                    categories = list(
                        encoder.categories_[
                            cat_cols.index(field)
                        ]
                    )

                    cat_values[field] = st.selectbox(
                        field.replace("_", " "),
                        options=categories,
                        key=f"cat_{field}"
                    )


    # ==============================================
    # PREDICTION BUTTON
    # ==============================================

    st.write("")

    button_col1, button_col2, button_col3 = st.columns(
        [1, 2, 1]
    )

    with button_col2:

        predict_button = st.form_submit_button(
            "🚀 Predict Delivery Time",
            use_container_width=True
        )


# ==================================================
# 7. MODEL PREDICTION
# ==================================================

if predict_button:

    try:

        # Step 1: Numerical input DataFrame

        input_num_df = pd.DataFrame(
            [num_values],
            columns=num_cols
        )

        # Step 2: Categorical input DataFrame

        input_cat_df = pd.DataFrame(
            [cat_values],
            columns=cat_cols
        )

        # Step 3: OneHotEncoder

        encoded_input = encoder.transform(
            input_cat_df
        )

        encoded_df = pd.DataFrame(
            encoded_input,
            columns=encoder.get_feature_names_out(cat_cols)
        )

        # Step 4: Combine numerical and encoded features

        final_input = pd.concat(
            [
                input_num_df.reset_index(drop=True),
                encoded_df.reset_index(drop=True)
            ],
            axis=1
        )

        # Step 5: Maintain training feature order

        final_input = final_input[feature_columns]

        # Step 6: Select the same 20 features

        selected_input = selector.transform(
            final_input
        )

        # Step 7: Scale features

        scaled_input = scaler.transform(
            selected_input
        )

        # Step 8: Predict

        prediction = model.predict(
            scaled_input
        )[0]

        # ==========================================
        # 8. DISPLAY PREDICTION RESULT
        # ==========================================

        st.write("")
        st.divider()

        st.markdown(
            """
            <h2 style="text-align:center; color:#172D3B;">
                🎯 Your Prediction Result
            </h2>
            """,
            unsafe_allow_html=True
        )

        
        st.markdown(f"""
            <div class="result-card">
                <div class="result-label">
                    Estimated Food Delivery Time
                </div>
                <div class="result-value">
                    {float(prediction):.2f} Minutes
                </div>
                <div class="result-caption">
                    Predicted using Tuned Random Forest Regressor
                </div>
            </div>
            """, unsafe_allow_html=True
            )
        

        st.success(
            "Your delivery time prediction was generated successfully!"
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")

        st.info(
            "Please verify that your saved model and "
            "preprocessing files match your training notebook."
        )


# ==================================================
# 9. FOOTER
# ==================================================

st.write("")
st.divider()

st.markdown(
    """
    <p style="text-align:center; color:#64748B;">
        🍔 FoodInTime | Food Delivery Time Prediction
        <br>
        Built using Python, Scikit-learn and Streamlit
    </p>
    """,
    unsafe_allow_html=True
)
