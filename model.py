from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "economy.pkl")


@st.cache_data
def load_economy_data():
    return pd.read_csv(BASE_DIR / "india.csv")


st.set_page_config(
    page_title="India GDP Forecast",
    page_icon="IN",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f4f7fb;
    }
    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0);
    }
    .main .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e7edf5;
        border-radius: 12px;
        padding: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

economy = load_economy_data()
model = load_model()

st.title("India GDP Forecast")
st.caption("Linear regression forecast based on annual GDP data.")

with st.sidebar:
    st.header("Forecast")
    min_year = int(economy["year"].min())
    max_year = int(economy["year"].max())

    year = st.number_input(
        "Year",
        min_value=min_year,
        max_value=2100,
        value=max_year + 1,
        step=1,
    )

    predict = st.button(
        "Predict GDP",
        type="primary",
        use_container_width=True,
    )

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Latest data year", f"{max_year}")

with col2:
    latest_gdp = float(economy.iloc[-1]["gdp_usd"])
    st.metric("Latest GDP", f"${latest_gdp / 1e12:.2f}T")

with col3:
    latest_growth = float(economy.iloc[-1]["gdp_growth"])
    st.metric("Latest GDP growth", f"{latest_growth:.2f}%")

st.divider()

if predict:
    predicted_gdp = float(model.predict([[year]])[0][0])

    st.subheader("Forecast result")
    result_col1, result_col2 = st.columns(2)

    with result_col1:
        st.metric(
            f"Predicted GDP for {year}",
            f"${predicted_gdp:,.0f}",
        )

    with result_col2:
        if predicted_gdp >= 1e12:
            st.metric(
                "In trillions",
                f"${predicted_gdp / 1e12:.2f}T",
            )

st.subheader("Historical GDP trend")

chart_data = economy[["year", "gdp_usd"]].copy()
chart_data["GDP (USD trillions)"] = chart_data["gdp_usd"] / 1e12
st.line_chart(
    chart_data.set_index("year")["GDP (USD trillions)"],
    use_container_width=True,
)

with st.expander("View historical data"):
    st.dataframe(
        economy,
        use_container_width=True,
        hide_index=True,
    )
