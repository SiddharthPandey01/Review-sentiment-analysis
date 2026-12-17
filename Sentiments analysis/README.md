# Movie Review Sentiment Classification

A Python NLP project that explores different text-representation techniques and machine-learning models to classify movie reviews by sentiment.

The project is implemented in the Jupyter Notebook: `text-classification.ipynb`.

## Project overview

The notebook works with a movie-review dataset containing two columns:

- `review` — the text of a movie review
- `sentiment` — the sentiment label for that review

It selects the first 20,000 rows, cleans the review text, converts sentiment labels into numeric values, and compares several text-vectorization and classification approaches.

## Techniques explored

### Text preprocessing
- Remove HTML tags
- Convert text to lowercase
- Remove stopwords
- Remove duplicate rows

### Text representation
- Bag of Words (CountVectorizer)
- Bag of Words with a limited vocabulary
- Unigram and bigram features
- TF-IDF
- Pre-trained GloVe word vectors (`glove-wiki-gigaword-50`) through Gensim
- spaCy document vectors using `en_core_web_sm`

### Models and evaluation
- Multinomial Naive Bayes
- Random Forest Classifier
- Gaussian Naive Bayes (for spaCy document vectors)
- Accuracy score
- Confusion matrix

## Repository structure

```text
.
├── text-classification.ipynb
├── movie_review.csv          # Add the dataset locally; it is not included
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment (recommended)

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install the spaCy English model

```bash
python -m spacy download en_core_web_sm
```

### 5. Add the dataset

Place `movie_review.csv` in the project root (the same directory as the notebook).

The notebook currently reads the dataset from a machine-specific Windows path:

```python
temp_df = pd.read_csv(r'E:\AI\NLP\movie_review.csv')
```

For a portable GitHub project, change that line to:

```python
temp_df = pd.read_csv("movie_review.csv")
```

The CSV must contain the `review` and `sentiment` columns. The dataset itself is not included in this repository; make sure you have permission to share it before uploading it to GitHub.

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `text-classification.ipynb` and run the cells in order.

## Notes

- The notebook downloads the GloVe model using Gensim's downloader. The first run may require an internet connection and additional disk space.
- The notebook downloads the NLTK stopwords corpus. If it is not already installed, run:

  ```python
  import nltk
  nltk.download("stopwords")
  ```

- The notebook currently uses the first 20,000 rows of the CSV and a train/test split with `test_size=0.2` and `random_state=1`.
- Model scores depend on the dataset and execution environment. Run the notebook to obtain your results; no accuracy value is claimed here.
- This repository contains an experimental notebook workflow, not a deployed prediction API or web application.

## Future improvements

- Use a relative dataset path and add clearer dataset validation.
- Put preprocessing and vectorization inside a scikit-learn pipeline.
- Compare models using precision, recall, F1-score, and cross-validation in addition to accuracy.
- Save the best-performing model and vectorizer for reuse.
- Add a small interface or API for predicting sentiment on new reviews.

## License

Add a license file before distributing or reusing this project. Also check the dataset's license and usage terms separately.
