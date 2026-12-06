# Customer Churn Analysis & Retention Analytics

## Files
- `app.py` — Streamlit dashboard and Gemini-powered chatbot
- `customer_churn_cleaned.csv` — cleaned customer dataset
- `requirements.txt` — Python dependencies

## Run locally (Windows CMD)
```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `customer_churn_cleaned.csv`.
3. Open https://share.streamlit.io/ and connect your GitHub account.
4. Choose the repository, branch, and `app.py` as the main file.
5. Open App settings → Secrets and add:
   ```toml
   GEMINI_API_KEY = "PASTE_YOUR_NEW_GEMINI_API_KEY_HERE"
   ```
6. Deploy the app.

Keep the Gemini API key only in Streamlit Secrets. Never upload it to GitHub or write it in `app.py`.
