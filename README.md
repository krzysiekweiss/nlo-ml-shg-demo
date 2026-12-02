# Predict crystal noncentrosymmetry

The Streamlit app screens a chemical formula using one of six published LightGBM models. Choose a training database and chemical domain to see the NCS score and the predicted class at the model's reference threshold.

## Run locally

From this directory, using Python 3.11:

```sh
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Try `LiNbO3` with Materials Project and the inorganic domain. The app downloads each selected model from the [published release](https://github.com/krzysiekweiss/nlo-ml-shg-reproducibility/releases/tag/paper-v2-models-v1) on first use. To use downloaded files, set `NLO_MODELS_DIR` to their directory before starting Streamlit.

## Deploy for public access

In [Streamlit Community Cloud](https://share.streamlit.io/), deploy this repository with `streamlit_app.py` as the entry point and select Python 3.11 under Advanced settings. In the app settings, set Sharing to public and share the app's Streamlit URL. Visitors can run predictions without a GitHub account.

## GitHub Issues demo

[Submit a chemical formula through GitHub Issues](https://github.com/krzysiekweiss/nlo-ml-shg-demo/issues/new?template=predict-ncs.yml) to get the prediction as a comment. This route uses a GitHub account and publishes the submitted formula and result.

[Publication code and model documentation](https://github.com/krzysiekweiss/nlo-ml-shg-reproducibility).
