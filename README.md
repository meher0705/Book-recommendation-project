# Intelligent Book Recommendation System

A review-driven book discovery app that ranks, compares, and explains books based on what readers actually write in their reviews—rather than bestseller rankings or simple star averages alone.

The pipeline processes **403,138 reader reviews** across **1,024 deduplicated books** (merged from 1,055 title–author pairs) mapped to **47 parent genres**, and exports a self-contained offline HTML web app (`book_recommender.html`) that runs in any browser without installation or a backend server.

---

## What It Does
* **Explains Every Recommendation:** Ranks books using reader review sentiment, predicted star ratings, and review similarity, showing positive-review share, top praise terms, real review quotes, and positive/negative review excerpts.
* **Mood & Keyword Search:** Lets readers search by free text (such as *"what are you in the mood for?"*), one or more genres, author name, or title keywords, and filter by minimum rating, minimum positive-review share, and minimum review count.
* **Similar Books Discovery:** Finds books whose reader reviews describe them in a similar way using cosine similarity over review TF-IDF vectors, with an option to restrict results to the same genre.
* **Live Review Analyzer:** Lets users paste or type a review to see a predicted rating out of 5, overall tone percentage, and positive/negative cue words evaluated directly in the browser.
* **Book & Author Views:** Provides detailed pages for individual books and authors, including metadata, keywords, themes, quotes, real reviews, and related titles.



## How the Pipeline Works

### 1. Data Pre-processing (`Codes/preprocessing_assignment2.ipynb`)
* Automatically searches common local directories for `books_final_boss.parquet` (next to the notebook, in `data/`, one folder up, or in `Downloads`, `Desktop`, or `Documents`).
* Normalizes and maps 112 raw genre labels (366 genre/sub-genre pairs) to **47 parent genres** using exact rule tables with an automated coverage check and mapping report (`genre_mapping_report.csv`).
* Merges editions and translations into unique books via `Book_Key` (normalized title + first author surname), consolidating 1,055 title–author pairs into **1,024 books** while keeping all **403,138 reviews** intact.
* Generates review-level and book-level datasets (`book_reviews.parquet`, `books_catalog_with_reviews.parquet`, `books_clean.parquet`), a Bayesian weighted genre baseline (`top_10_books_by_genre.csv`), and runs **13 automated sanity checks**.

### 2. NLP Review Processing (`Codes/book_ai_subsystems_review_based.ipynb`)
* Cleans review markup (HTML entities, tags, links, whitespace) and combines review summaries with review text.
* Extracts TF-IDF unigram and bigram features (`min_df=5`, `max_df=0.90`, up to `100,000` terms, sublinear term frequency, preserving negation/context words) with random seed `42`.
* Trains and evaluates sentiment classification on 200,000 labeled reviews split by book (`GroupShuffleSplit`: 70% train, 15% validation, 15% test; 4–5 stars = positive, 1–2 stars = negative, 3 stars scored separately as neutral), selecting **Logistic Regression** (`C=4.0`) over Multinomial Naive Bayes and VADER.
* Computes per-book `Sentiment_Score`, `Positive_Share`, `Best_Quote`, TF-IDF keywords (excluding generic review and opinion filler terms), and **10 NMF themes**.

### 3. Rating Prediction & Similarity (`Codes/book_ai_subsystems_review_based.ipynb`)
* Samples up to 150 random reviews per book (68,197 reviews across 1,024 books) and trains **Ridge regression** (`alpha=1.0`, tuned on a held-out 20% book split) alongside **Logistic Regression** (`C=4.0`).
* Uses 5-fold `GroupKFold` out-of-fold evaluation grouped by book so each book's rating prediction comes from models that did not train on that book's reviews, with genre-mean shrinkage (`m=15`).
* Combines standardized scores (`Review_Score = 0.5 * z(Text_Star_adj) + 0.5 * z(Text_Pos_adj)`) and surfaces top **Praise** terms from positive model weights.
* Computes **K-Nearest Neighbours (cosine similarity)** on normalized book review TF-IDF vectors (top `K=30` neighbors stored per book, displaying top 10) for similar-book recommendations and free-text query matching.

### 4. Offline Web App (`book_recommender.html`)
* Exported by the final cell of the AI notebook with embedded book/review records, similar-book lists, keyword indices, and TF-IDF, Ridge, and Logistic Regression model weights.
* Runs locally in desktop or mobile browsers with no server required and verifies its browser-side predictions against Python reference outputs on load.



## Model & Ranking Highlights
* **Sentiment Classification:** Logistic Regression (`C=4.0`) reached **0.945 accuracy**, **0.929 balanced accuracy**, **0.919 macro-F1**, **0.874 negative-class F1**, and **0.981 ROC-AUC** on test books (16,320 reviews), outperforming Multinomial Naive Bayes (`0.845` macro-F1) and VADER (`0.686` macro-F1 on the 5,000-review comparison set), with book-level sentiment correlating with mean star ratings at **Spearman 0.808**.
* **Out-of-Fold Rating Prediction:** Achieved **0.176 MAE** in stars (vs. `0.321` global mean baseline) and **0.883 Spearman** correlation across unseen books with ≥ 20 reviews (`0.580` review-level MAE vs. `0.947` baseline).
* **Within-Genre Ranking:** Across 11 evaluated genres, the combined Ridge + Logistic Regression score achieved **0.745 Precision@5** against review mean star ratings (vs. `0.327` popularity baseline and `0.284` random baseline) and **0.582 Precision@5** against catalogue `Average_Rating` (vs. `0.364` popularity and `0.290` random).



## Repository Layout
```text
├── Codes/
│   ├── preprocessing_assignment2.ipynb
│   └── book_ai_subsystems_review_based.ipynb
├── screenshots/                # Optional UI & evaluation screenshots
├── requirements.txt
├── .gitignore
└── README.md
