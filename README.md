# Netflix Content Intelligence & Recommendation System

A Streamlit application implementing all six tasks in the Auspify Technologies Machine Learning Task List using the supplied `Dataset.csv`.

## Included tasks

1. **Content recommendation** — TF-IDF vectorization and cosine similarity using type, genres, country and director.
2. **Content type prediction** — Logistic Regression classification for Movie vs TV Show.
3. **Audience rating classification** — Multi-class Logistic Regression for the `rating` label. Labels with fewer than 10 rows are excluded from this model to make evaluation more reliable.
4. **Content segmentation** — K-Means clustering with a 2D TruncatedSVD visualization.
5. **Trend forecasting** — Linear Regression baseline on annual counts derived from `date_added`.
6. **Content analytics engine** — Catalogue summaries, charts and data-quality checks.

## Requirements

- Windows 10/11, macOS or Linux
- Python 3.10 or newer
- Internet connection for the first installation only

## Run locally (recommended)

### 1. Install Python
Install Python 3.10+ from https://www.python.org/downloads/. On Windows, select **Add Python to PATH** during setup.

### 2. Extract the ZIP
Extract the project folder. Keep `data/Dataset.csv` in the `data` folder.

### 3. Open a terminal in the project folder
In VS Code: **File → Open Folder** → select `netflix_content_intelligence`. Then open **Terminal → New Terminal**.

### 4. Create a virtual environment

Windows PowerShell:
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:
```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5. Install libraries
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Start the application
```bash
streamlit run app.py
```
The browser should open automatically at `http://localhost:8501`. If it does not, copy that address into Chrome.

### 7. Use the project
- Open **Overview** to inspect the dataset and charts.
- Open each numbered task tab.
- Click the relevant **Train**, **Recommend**, **Run**, or **Generate** button.
- Download cleaned data or cluster assignments when offered.
- Upload another compatible CSV from the sidebar if needed.

## Run on Google Colab (alternative)

1. Open https://colab.research.google.com/ and create a new notebook.
2. Upload `Dataset.csv` from the project `data` folder.
3. Install packages in a cell:
```python
!pip -q install streamlit scikit-learn plotly
```
4. Upload `app.py` and create a `data` folder in the Colab runtime, then place `Dataset.csv` inside it.
5. For a more straightforward hosted demo, use Streamlit Community Cloud (instructions below). Colab sessions are temporary and are not the best option for a permanent app.

## Publish online with Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, `README.md`, and `data/Dataset.csv`.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. The service installs dependencies from `requirements.txt`.
5. Share the generated app URL.

Do not upload private or licensed data to a public repository. The supplied project dataset is included in this ZIP for local use; check the dataset's redistribution terms before publishing it publicly.

## Project structure

```text
netflix_content_intelligence/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    └── Dataset.csv
```

## Important methodological notes

- The recommendation system is content-based. It does not learn individual viewing preferences because user interaction data is not provided.
- The `rating` column is a maturity/content rating category, not a customer star rating.
- The forecast predicts annual additions recorded in this dataset from `date_added`. It does not predict Netflix's real future catalogue or business results. A snapshot dataset and a simple linear trend are not sufficient for a reliable commercial forecast.
- The dataset does not include views, watch time, completion, revenue or customer satisfaction. The analytics tab therefore reports catalogue patterns rather than actual title success.
- Model accuracy depends on the supplied sample, feature quality and train/test split. Report the app's measured results; do not invent accuracy figures.

## Suggested submission checklist

- [ ] Source code (`app.py`)
- [ ] Dataset (`data/Dataset.csv`)
- [ ] `requirements.txt` and README
- [ ] Screenshots of each completed task tab
- [ ] GitHub repository URL (if available)
- [ ] Optional screen-recorded project demonstration

The internship PDF says project source code and screenshots are required; a GitHub link and demo video are listed as optional.
