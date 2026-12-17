# Isoko customer segment finder

A small web app that uses the K-Means model trained in the Practical CAT (Unsupervised Learning, Question 1)
to place a new Isoko Supermarket customer in one of four segments and suggest a promotion.

- `app.py`: the Streamlit app
- `isoko_scaler.joblib`, `isoko_kmeans.joblib`: the scaler and the model saved from the notebook
- `requirements.txt`, `.python-version`: the exact versions the model was saved with
- `render.yaml`: settings for deploying on Render

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.

The model was trained on simulated data. Author: IGIHOZO Bienvenue (26RP00279).
