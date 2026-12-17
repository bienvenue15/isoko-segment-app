# Isoko customer segment finder

Deployment of the K-Means model trained in the Practical CAT (Unsupervised Learning, Question 1).
The app places an Isoko Supermarket customer in one of four segments and recommends a promotion.

## Pages

- **Home:** the problem and how to use the app
- **Find segment:** classify one customer, or upload a CSV file to classify many and download the results
- **The four segments:** the centre of each segment (read from the deployed model), its profile and its recommended action
- **About the model:** how the model was built, how the app uses it, and its limits

## Files

- `app.py`: the Streamlit app
- `isoko_scaler.joblib`, `isoko_kmeans.joblib`: the scaler and the model saved from the notebook
- `assets/`: charts from the notebook
- `requirements.txt`, `.python-version`: the exact versions the model was saved with
- `render.yaml`: settings for deploying on Render

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The model was trained on simulated data. Author: IGIHOZO Bienvenue (26RP00279), RP Kigali College.
