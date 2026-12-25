## Run LogInsight

You need [Python 3](https://www.python.org/downloads/) (tested on 3.13) and
[Node.js](https://nodejs.org) 20.9 or newer. Then get the code:

```bash
git clone -b llm_integration_and_dashboard https://github.com/Neil-Varghese/LogInsight.git
```

### The easy way

Open the `LogInsight` folder and double-click:

- **Windows:** `start.bat`
- **Mac:** `start.command`
- **Linux:** run `python3 start.py` in a terminal

The first run installs everything and builds the dashboard, which can take several
minutes. After that it starts quickly. Your browser opens by itself: click
**Get started** and create an account. Keep the window open while you use
LogInsight, and press Ctrl+C in it to stop.

### Step by step

Use this only if you'd rather not use the launcher.

**1. Go to the project root**

```bash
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
| `http://localhost:8000/` says "not found" | The dashboard isn't built yet. Stop the server, then use the launcher or do step 3. |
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
