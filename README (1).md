# XAUUSD SMC Mobile Web Dashboard

## Android-only deployment
You can do the setup from Android Chrome; no computer or Python installation on your phone is required.

1. Download and extract this ZIP on your phone.
2. Sign in or create an account at https://github.com/.
3. Create a new repository, e.g. `xauusd-smc-dashboard`.
4. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
5. Visit https://share.streamlit.io/ and sign in with GitHub.
6. Select **Create app**, choose your repository, branch `main`, and main file `app.py`.
7. Deploy and wait for the build. Streamlit gives you a web URL.
8. Open that URL in Android Chrome. Use the three-dot menu and choose **Add to Home screen**.

## CSV formats
Price CSV: `timestamp,open,high,low,close` (prefer 5-minute data, timestamps UTC).
Optional news CSV: `timestamp,event` (include CPI/NFP event times in UTC).

## Run locally
`pip install -r requirements.txt`
`streamlit run app.py`

## Safety
Educational paper-trading only. No broker integration or live order execution. SMC detections are simplified proxies. Backtesting omits real-world trading costs and execution effects. No profits are guaranteed.
