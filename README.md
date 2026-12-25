## Run LogInsight

You need Python 3 (tested on 3.13) and Node.js 20.9 or newer. Run everything
from the project root unless a step says otherwise.

**1. Get the code**

```bash
git clone -b llm_integration_and_dashboard https://github.com/Neil-Varghese/LogInsight.git
cd LogInsight
```

**2. Install the Python packages** (once)

```bash
python -m pip install tensorflow pandas scikit-learn regex
python -m pip install --no-deps logparser3
```

`logparser3` is installed separately because it asks for an old version of
`regex` that may fail to install on newer Python versions.

**3. Build the dashboard** (once, and again after changing anything in `dashboard/`)

```bash
cd dashboard
npm ci
npm run build
cd ..
```

**4. Start the server**

```bash
python backend/server.py
```

On macOS or Linux, use `python3` instead of `python`.

**5. Open http://localhost:8000/**, click **Get started** and create an account.
Accounts are stored only on your own computer, so everyone creates their own.

**Optional:** the **Explain** buttons need a Gemini API key. Put it in a file
named `.env` in the project root, and never commit that file:

```
GEMINI_API_KEY=your-key-here
```

### If something goes wrong

| What you see | What to do |
|---|---|
| `http://localhost:8000/` says "not found" | The dashboard isn't built yet. Do step 3. |
| "No test sets found" on the old page (`/frontend/`) | You aren't signed in. Sign in at http://localhost:8000/login/, then reload. |

### Test sets

The app lists every non-hidden file in `test sets/`. Refresh the page after
adding or deleting files. Files are scored with `models/lstm_model(v2).keras`,
and progress is printed in the terminal running the server.

---

log-anomaly-explainer/
│
├── backend/
│   │
│   ├── app/
│   │   ├── main.py                 # FastAPI entry point
│   │   ├── config.py
│   │   │
│   │   ├── api/
│   │   │     predict.py
│   │   │
│   │   ├── preprocessing/
│   │   │     parser.py
│   │   │     sessionizer.py
│   │   │     encoder.py
│   │   │     pipeline.py
│   │   │
│   │   ├── models/
│   │   │     lstm_loader.py
│   │   │     predictor.py
│   │   │
│   │   ├── llm/
│   │   │     prompt_builder.py
│   │   │     explainer.py
│   │   │
│   │   ├── schemas/
│   │   │     request.py
│   │   │     response.py
│   │   │
│   │   └── utils/
│   │
│   ├── saved_models/
│   │     lstm.keras
│   │
│   ├── artifacts/
│   │     tokenizer.pkl
│   │     vocab.pkl
│   │     label_encoder.pkl
│   │
│   ├── sample_logs/
│   │
│   └── requirements.txt
│
├── frontend/
│
├── research/
│     preprocessing_pipeline.ipynb
│     LSTM.ipynb
│
└── README.md
