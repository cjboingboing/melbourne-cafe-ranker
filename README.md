# Melbourne Cafe Sentiment Ranker

An NLP learning project that fetches Google Reviews for cafes around Melbourne and ranks them across four dimensions — price/value, atmosphere, wait time, and food quality — using four different sentiment analysis methods. Built to compare NLP approaches side by side, from simple keyword counting to transformer-based sentence embeddings.

![Python](https://img.shields.io/badge/python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/streamlit-1.35+-red)

---

## Features

- **Four NLP methods** implemented and compared:
  - TF-IDF keyword scoring — simple baseline, fully interpretable
  - Word2Vec / GloVe word embeddings — captures synonyms without explicit keyword lists
  - Sentence Transformers (`all-MiniLM-L6-v2`) — context-aware, best semantic accuracy
  - VADER — rule-based lexicon, handles punctuation and slang with no ML overhead

- **Method benchmarking** — Pearson and Spearman correlation of each method's scores against Google's star rating (weak ground truth), with scatter plots and a summary table

- **Dimension-score PCA** — projects each cafe into 2D using PCA on its four dimension scores, so cafes with similar profiles cluster together; axis labels are derived from PCA loadings

- **Streamlit dashboard** with ranked tables, per-cafe radar charts, and interactive visualisations

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/yourusername/melbourne-cafe-ranker.git
cd melbourne-cafe-ranker
pip install -r requirements.txt
```

### 2. Get a Google Maps API key

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a project (or use an existing one)
3. Enable the **Places API**
4. Go to **Credentials → Create Credentials → API Key**
5. Restrict the key to the Places API to limit exposure

### 3. Add your key to `.env`

Create a `.env` file in the project root (this file is gitignored and never committed):

```
GOOGLE_MAPS_API_KEY=your_key_here
```

### 4. Run

```bash
streamlit run cafe_ranker.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Usage

1. Enter a search query in the sidebar (e.g. `cafes in Fitzroy` or `specialty coffee Melbourne CBD`)
2. Set the number of cafes to fetch (5–40)
3. Select which NLP methods to run — VADER is instant; Word2Vec and Sentence Embeddings download ~66 MB and ~80 MB models on first use (cached after that)
4. Click **Fetch & Analyse**

Results are cached in `data/` so repeat runs don't hit the API again. Click **Clear cache** in the sidebar to force a fresh fetch.

---

## Project structure

```
├── cafe_ranker.py      # Streamlit app
├── fetch.py            # Google Places API + JSON caching
├── scoring.py          # Runs NLP methods, aggregates per-cafe results
├── analysis.py         # Benchmarking (correlation) + PCA projection
├── nlp/
│   ├── base.py         # Dimension keyword anchors + normalisation
│   ├── tfidf.py        # Method 1: TF-IDF
│   ├── word2vec.py     # Method 2: GloVe word embeddings
│   ├── sentence.py     # Method 3: Sentence transformers
│   └── vader.py        # Method 4: VADER
├── requirements.txt
└── .env.example        # API key template
```

---

## Limitations

- Google Places API returns a maximum of **5 reviews per cafe** on the free tier, which limits the depth of NLP analysis
- Correlation with Google's star rating is a weak proxy — star ratings reflect overall satisfaction, not individual dimensions
- With ~15 cafes, statistical significance (p < 0.05) is hard to achieve; the benchmarking is illustrative rather than conclusive

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `sentence-transformers` | Sentence embedding model |
| `gensim` | GloVe word vectors |
| `vaderSentiment` | Rule-based sentiment |
| `scikit-learn` | TF-IDF, PCA, t-SNE |
| `umap-learn` | UMAP dimensionality reduction |
| `scipy` | Pearson/Spearman correlation |
| `plotly` | Interactive charts |
| `streamlit` | Dashboard framework |
