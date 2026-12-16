# Intelligent Book Recommendation System

A review-driven book discovery app that ranks, compares, and explains books based on what readers actually write in their reviews—rather than bestseller lists or simple star averages alone.

The pipeline processes **403,138 reader reviews** across **1,024 deduplicated books** (merged from 1,055 title–author pairs) mapped to **47 parent genres**, and exports a self-contained offline HTML web app (`book_recommender.html`) that runs in any browser with no installation or backend server.

> **Data Availability Note:** No raw or generated datasets (`.parquet` or `.csv` files) are stored in this repository. To run the notebooks locally, download the dataset from the Kaggle link at the bottom of this page and place `books_final_boss.parquet` in one of the auto-detected folders listed under **Running Locally**.

---

## App Preview & Screenshots
UI screenshots demonstrating the main views are available in the [`screenshots/`](screenshots/) folder:
* **Find Books:** Search by mood/free text, genres, author, or title with rating and review filters (`screenshots/find-books.png`).
* **Similar Books:** Content-based recommendations ranked by review similarity (`screenshots/similar-books.png`).
* **Analyse a Review:** Live browser-side star rating and tone prediction (`screenshots/analyse-review.png`).
* **More Info:** Detailed book and author pages with real positive and negative review excerpts (`screenshots/more-info.png`).

*(Update the filenames above if your image names inside `screenshots/` differ.)*

---

## Key Features & Tabs
* **Find Books:** Search by free text (*"What are you in the mood for?"*), one or more genres (alternating across selected genres), author name, or title keywords. Filter by minimum rating, minimum positive-review share (50–90%), and minimum review count (default `20`), and sort by *Best match* (70% review score + 30% free-text match), *Highest rating*, *Most positive reviews*, or *Most reviewed* (showing 5, 10, or 20 books).
* **Explainable Cards:** Every book card displays predicted rating, positive-review share, review count, a plain-language reason, top praise terms, a real review quote, and quick links to *More info*, *Read reviews* (description, keywords, top positive and top negative real reviews, similar books), and *More like this*.
* **Similar Books:** Look up any book and view the top 10 most similar books with similarity percentages based on reader review language, with an option to filter to the same genre only.
* **Analyse a Review:** Paste or type any review to see its expected star rating out of 5, overall tone percentage, and positive/negative cue words evaluated directly in the browser.
* **More Info (Book & Author Pages):** View complete book metadata (author, genre, publication year, publisher, catalogue rating and count, review stats, praise/topic keywords, description, quote, positive/negative reviews, other books by the author, and similar books) or inspect an author's full catalogue and average metrics.

---

## Dataset Overview (External — Not Included in Repo)
Because the raw and intermediate data files are large, they are excluded from version control and must be downloaded separately to re-run the pipeline:
* **Expected Input File:** `books_final_boss.parquet` (**403,138 rows**, 12 columns: `Title`, `Authors`, `Genre`, `Sub-Genre`, `Description`, `Published_Year`, `Publisher`, `Average_Rating`, `Ratings_Count`, `Text_Review`, `Review_Summary`, `Review_Score`).
* **Review Score Breakdown:**
  * **5 stars:** 248,591 (61.7%)
  * **4 stars:** 77,206 (19.2%)
  * **3 stars:** 33,143 (8.2%)
  * **2 stars:** 19,527 (4.8%)
  * **1 star:** 24,671 (6.1%)
* **Scale:** ~390 reviews per book on average across 1,024 unique books and 47 parent genres.

---

## How the Pipeline Works

### 1. Data Pre-processing (`Code/preprocessing_assignment2.ipynb`)
* **Auto File Discovery:** Searches common local paths (`./`, `data/`, `../`, `Downloads`, `Desktop`, `Documents`) for `books_final_boss.parquet`.
* **Deterministic Genre Mapping:** Normalizes labels (lowercase, stripped spaces/dots) and maps 112 raw `Genre` values and 366 `Genre` / `Sub-Genre` pairs into **47 parent genres** via exact rule tables (`166` sub-genre rules + `47` raw `Genre`-only rules), halting on any unmapped label and exporting `genre_mapping_report.csv`.
* **Edition Merging (`Book_Key`):** Merges translations and editions of the same work using normalized title + first author surname (`1,055` title–author pairs → `1,024` unique books) while keeping the edition with the most ratings and preserving all `403,138` reviews.
* **Baselines & Verification:** Computes a Bayesian weighted catalogue rating baseline (`Score = v/(v+m)·R + m/(v+m)·C`, with `m` = 60th percentile of `Ratings_Count`) and runs **13 automated sanity checks** verifying zero unmapped rows, valid parent genres, unique `Book_Key`s, and exact review counts.

### 2. NLP Review Processing (`Code/book_ai_subsystems_review_based.ipynb`)
* **Text Cleaning:** Decodes HTML entities, strips HTML tags and URLs, collapses whitespace, and prepends `Review_Summary` to `Text_Review`.
* **Feature Extraction:** Uses `TfidfVectorizer` with unigrams and bigrams, `min_df=5`, `max_df=0.90`, `max_features=100,000`, sublinear TF, accent stripping, and negation/stop words retained (`random_state=42`).
* **Sentiment Classification:** Sampled 200,000 labeled reviews split by book (`GroupShuffleSplit`: 70% train / 15% validation / 15% test; 4–5 stars = positive, 1–2 stars = negative, 3 stars scored separately). Selected **Logistic Regression** (`C=4.0`, `class_weight="balanced"`) over Multinomial Naive Bayes (`alpha=0.1`) and VADER.
* **Book-Level Features:** Computes per-book `Sentiment_Score` (mean `p_positive`), `Positive_Share` (`p_positive >= 0.5`), `Best_Quote`, book-level TF-IDF keywords (filtering generic review and opinion filler terms), and **10 NMF themes**.

### 3. Rating Prediction & Similarity (`Code/book_ai_subsystems_review_based.ipynb`)
* **Rating Prediction:** Samples up to 150 random reviews per book (`68,197` reviews across `1,024` books) and trains **Ridge regression** (`alpha=1.0`, tuned on a held-out 20% book split) alongside **Logistic Regression** (`C=4.0`).
* **Out-of-Fold Evaluation & Shrinkage:** Uses 5-fold `GroupKFold` grouped by book so every book is scored by models that never trained on its reviews, then shrinks scores toward the genre mean (`(n·mean + m·genre_mean) / (n + m)`, `m=15`).
* **Combined Score & Praise Extraction:** Combines standardized scores (`Review_Score = 0.5 * z(Text_Star_adj) + 0.5 * z(Text_Pos_adj)`) and multiplies Logistic Regression feature weights by book phrase frequencies to extract top **Praise** phrases.
* **Similar Books & Mood Search:** Computes **K-Nearest Neighbours (cosine similarity)** on L2-normalized review TF-IDF vectors (top `K=30` neighbors stored per book, top 10 shown) and blends free-text query cosine similarity (`w_likes = 0.30`) with `Review_Score` (`0.70`) for *Best match* ranking.

### 4. Offline Web App (`book_recommender.html`)
* Included directly in this repository (`book_recommender.html`) and also generated by the final cell of `book_ai_subsystems_review_based.ipynb`, embedding processed book records, top 3 positive and top 3 negative real reviews per book, similar-book lists, keyword indices, and TF-IDF, Ridge, and Logistic Regression model weights into a single standalone HTML/CSS/JS file.
* Re-implements TF-IDF preprocessing and model scoring in JavaScript and runs a startup self-check against 4 reference reviews and a genre ranking computed in Python (flagging if discrepancy > `0.01`).

---

## Evaluation Summary

| Task | Model / Method | Key Metrics |
| :--- | :--- | :--- |
| **Sentiment (Test Books, 16,320 reviews)** | **Logistic Regression (`C=4`)** | **0.945** Acc \| **0.929** Bal. Acc \| **0.919** Macro-F1 \| **0.874** Neg F1 \| **0.981** ROC-AUC |
| **Sentiment (Test Books, 16,320 reviews)** | Multinomial Naive Bayes (`alpha=0.1`) | 0.907 Acc \| 0.809 Bal. Acc \| 0.845 Macro-F1 \| 0.747 Neg F1 \| 0.961 ROC-AUC |
| **Sentiment (5,000-Review Comparison)** | VADER Lexicon (Baseline) | 0.800 Acc \| 0.680 Bal. Acc \| 0.686 Macro-F1 \| 0.496 Neg F1 \| 0.764 ROC-AUC |
| **Book-Level Sentiment Correlation** | `Sentiment_Score` vs. Mean Stars (1,024 books) | **0.808** Spearman correlation |
| **Rating Prediction (Unseen Books, ≥ 20 reviews)** | **Ridge + Genre Shrinkage (`m=15`)** | **0.176** MAE stars (vs. `0.321` mean baseline) \| **0.883** Spearman |
| **Genre Ranking (11 genres, ≥ 8 books)** | **Combined (Ridge + LogReg)** | **0.745** Precision@5 (review stars) \| **0.582** Precision@5 (catalogue rating) |
| **Genre Ranking Baselines** | Popularity / Random | 0.327 / 0.284 Precision@5 (review stars) \| 0.364 / 0.290 (catalogue rating) |

---

## Repository Structure
```text
├── Code/                                        # Jupyter notebooks (datasets & generated folders excluded)
│   ├── preprocessing_assignment2.ipynb          # Data cleaning, genre mapping, Book_Key merging, sanity checks
│   └── book_ai_subsystems_review_based.ipynb    # Sentiment, rating prediction, KNN similarity, HTML export
├── screenshots/                                 # UI screenshots of the web application
├── book_recommender.html                        # Ready-to-open standalone offline web application
├── requirements.txt                             # Python dependencies
├── .gitignore                                   # Excludes local datasets, generated artifacts, and checkpoints
└── README.md
