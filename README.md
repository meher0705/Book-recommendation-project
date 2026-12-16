# Intelligent Book Recommendation System

An end-to-end content-based book recommendation system prototype developed for **ICT304 (AI System Design)**. The system processes a dataset of over 41,000 books and user reviews to generate personalized book recommendations using natural language processing, unsupervised clustering, and automated genre classification.

## Key Features
* **Large-Scale Data Processing:** Cleaned, transformed, and stored 41,000+ book and review records efficiently using **Pandas** and **Apache Parquet**.
* **NLP Feature Extraction:** Applied **TF-IDF (Term Frequency–Inverse Document Frequency)** vectorization to book descriptions, metadata, and review text to capture semantic similarity.
* **Unsupervised Clustering:** Grouped similar titles using **K-Means clustering** to improve recommendation relevance and topic discovery.
* **Zero-Shot Genre Mapping:** Classified and standardized book genres without manual labeling using zero-shot classification techniques.

## Tech Stack
* **Language:** Python
* **Data Processing:** Pandas, NumPy, PyArrow (Parquet)
* **Machine Learning & NLP:** Scikit-learn (TF-IDF, K-Means, Cosine Similarity), Zero-Shot Classification

## Project Structure
```text
├── notebooks/          # Jupyter notebooks for EDA, preprocessing, and modeling
├── src/                # Python scripts for recommendation pipeline
├── data/               # Sample dataset (full dataset excluded due to size limits)
├── requirements.txt    # Project dependencies
└── README.md
