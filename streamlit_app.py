"""Public, composition-based screening with the published LightGBM models."""

from html import escape
from pathlib import Path

import streamlit as st

from prediction_service import MAX_FORMULA_LENGTH, ModelUnavailableError, predict


DATABASES = {"mp": "Materials Project (MP)", "cod": "Crystallography Open Database (COD)"}
DOMAINS = {"inorganic": "Inorganic", "organic": "Organic", "metal-organic": "Metal–organic"}
SOURCE_URL = "https://github.com/krzysiekweiss/nlo-ml-shg-reproducibility"


def show_prediction(result):
    """Display the score, classification threshold and model used."""
    score = 100 * result["ncs_score"]
    threshold = 100 * result["threshold"]
    is_ncs = result["predicted_class"] == "NCS"
    classification = "Noncentrosymmetric (NCS)" if is_ncs else "Centrosymmetric (CS)"
    formula = escape(result["formula"])
    database = escape(DATABASES[result["dataset"]])
    domain = escape(DOMAINS[result["domain"]])
    st.html(
        f"""
        <div class="prediction-result">
          <div class="prediction-formula">{formula}</div>
          <div class="prediction-context">{database} · {domain}</div>
          <div class="prediction-value">{score:.2f}<span>%</span></div>
          <div class="prediction-label">NCS score</div>
          <div class="prediction-meter" role="img"
               aria-label="NCS score {score:.2f}%, class threshold {threshold:g}%">
            <div class="prediction-fill" style="width:{score:.4f}%"></div>
            <div class="prediction-tick" style="left:{threshold:.4f}%"></div>
          </div>
          <div class="prediction-threshold">Class threshold {threshold:g}%</div>
          <div class="prediction-class {'class-ncs' if is_ncs else 'class-cs'}"
               title="Class assigned using the unrounded score">
            {classification}
          </div>
        </div>
        """
    )


st.set_page_config(
    page_title="Predict crystal noncentrosymmetry",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.html(Path(__file__).with_name("style.css"))

st.markdown(
    """
    <header class="demo-intro">
      <h1>Predict crystal noncentrosymmetry</h1>
      <p>Screen a chemical composition using the published LightGBM models.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

form_column, result_column = st.columns([1.45, 1], gap="medium")
with form_column:
    with st.container(border=True, key="screening-form"):
        st.subheader("Chemical composition")
        with st.form("screening", border=False):
            formula = st.text_input(
                "Chemical formula", placeholder="e.g. LiNbO3", max_chars=MAX_FORMULA_LENGTH
            )
            st.caption("Use element symbols and stoichiometric amounts.")
            database = st.selectbox("Training database", DATABASES, format_func=DATABASES.__getitem__)
            domain = st.selectbox("Chemical domain", DOMAINS, format_func=DOMAINS.__getitem__)
            submitted = st.form_submit_button("Predict noncentrosymmetry", type="primary", width="stretch")
        if submitted:
            st.session_state.prediction = None
            try:
                with st.spinner("Running the LightGBM model…"):
                    st.session_state.prediction = predict(formula, database, domain)
            except ValueError as exc:
                st.error(str(exc))
            except ModelUnavailableError:
                st.error("The selected model is temporarily unavailable. Please try again.")

with result_column:
    with st.container(border=True, key="screening-result"):
        st.subheader("Prediction")
        prediction = st.session_state.get("prediction")
        if prediction is None:
            st.html(
                """
                <div class="prediction-empty">
                  Enter a formula and run a prediction to see the NCS score and class.
                </div>
                """
            )
        else:
            show_prediction(prediction)

st.markdown(
    f"""
    <footer class="demo-footer">
      <p>For a given model, polymorphs of the same composition receive the same estimate.</p>
      <div><a href="{SOURCE_URL}">Source code</a>
        <a href="{SOURCE_URL}/releases/tag/paper-v2-models-v1">Model release</a></div>
    </footer>
    """,
    unsafe_allow_html=True,
)
