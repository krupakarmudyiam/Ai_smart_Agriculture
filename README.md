# Ai_smart_agriculture

AI Smart Agriculture — Soil classification and crop recommendation system.

## Web App (Vercel-ready Flask Deployment)

`app.py` serves a responsive dark-green web dashboard and JSON API powered by Flask, Pillow, NumPy, pandas, and scikit-learn:

- `GET /` — Soil analysis & crop recommendation dashboard
- `GET /api/health` — Service and model status
- `GET /api/soil-defaults` — Typical NPK/weather defaults per soil type
- `POST /api/classify-soil` — Upload a soil image (`image`, max 4 MB) to estimate soil type and auto-fill parameters
- `POST /api/recommend-crop` — Predict the best crop (`Rice`, `Cotton`, `Wheat`, `Groundnut`, `Millet`) with model confidence scores

### Run locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`.

### Desktop Scripts

`Main.py` (Tkinter + TensorFlow `.keras` model) and `main1.py` (CustomTkinter + RGB heuristic) remain available for local desktop use. They are excluded from the Vercel serverless bundle via `vercel.json`.
