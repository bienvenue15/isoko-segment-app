# Isoko customer segment finder

Deployment of the K-Means model trained in the Practical CAT (Unsupervised Learning, Question 1).
The app places an Isoko Supermarket customer in one of four segments and recommends a promotion.

## Live app

https://isoko-segment-app.onrender.com (free plan: the first visit after a quiet period takes about one minute)

## Pages

- **Home:** the problem, the four segments and a map of the 300 training customers
- **Find segment:** move the sliders and the segment updates live, with closeness scores, a sample promotion message and the customer's position on the map; or upload a CSV file to classify many customers and download the results
- **The four segments:** each segment compared with the average customer, and all four side by side (values read from the deployed model)
- **Guess the segment:** a small game: read a customer's details, guess the segment, then see the model's answer
- **About the model:** how the model was built, how the app uses it, and its limits

## Files

- `app.py`: the Streamlit app
- `isoko_scaler.joblib`, `isoko_kmeans.joblib`: the scaler and the model saved from the notebook
- `isoko_pca.joblib`, `training_customers.csv`: used only to draw the customer map (simulated data, no identifiers)
- `.streamlit/config.toml`: colours
- `requirements.txt`, `.python-version`: the exact versions the model was saved with
- `render.yaml`: settings for deploying on Render

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The model was trained on simulated data. Author: IGIHOZO Bienvenue (26RP00279), RP Kigali College.
