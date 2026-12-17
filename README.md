# 🎮 PUBG Mobile Review Rating Prediction

A Text Mining and Natural Language Processing project for predicting PUBG Mobile user ratings from Google Play Store reviews using TF-IDF, Word2Vec, Machine Learning, and Deep Learning.

## 📌 Overview

This project focuses on analyzing user reviews of **PUBG Mobile** collected from the Google Play Store to build a model that predicts game ratings based on review text.

A total of **2,000 reviews** were collected using web scraping. The project applies various text mining techniques, starting from exploratory data analysis and text preprocessing to text representation and classification modeling.

Two text representation methods, TF-IDF and Word2Vec, are compared using two Machine Learning algorithms, Random Forest and Support Vector Machine (SVM). Additionally, an LSTM-based Deep Learning model is developed to explore another approach to rating prediction.

The project also investigates the impact of handling imbalanced data using SMOTE and Class Weight on model performance.

---

## 📂 Dataset

The dataset was collected from the Google Play Store using the `google-play-scraper` library.

### Data Collection

| Attribute | Description |
|---|---|
| Application | PUBG Mobile |
| Google Play App ID | `com.tencent.ig` |
| Language Parameter | English (`en`) |
| Country | Indonesia (`id`) |
| Sorting | Newest Reviews |
| Total Reviews | 2,000 |
| Target Variable | Rating (1–5 stars) |

### Dataset Features

The collected dataset contains 10 columns:

| Variable | Description |
|---|---|
| `Review ID` | Unique identifier of the review |
| `Username` | Name of the reviewer |
| `User Image` | Profile image URL |
| `Content` | Text of the user review |
| `Rating` | User rating from 1 to 5 |
| `Helpful Count` | Number of helpful votes |
| `Review Created Version` | Game version when the review was created |
| `Review Date` | Date and time of the review |
| `Reply Content` | Developer's response to the review |
| `Replied At` | Date and time of the developer's response |

The dataset was saved in CSV format as:

```bash
pubg_mobile_reviews.csv
```

---

## 🔄 Project Workflow

The project follows these main stages:

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Text Preprocessing
4. Text Representation
5. Machine Learning Classification
6. Deep Learning Classification
7. Performance Evaluation
8. Handling Class Imbalance

---

## 1. Data Collection

User reviews were collected from PUBG Mobile on the Google Play Store using `google-play-scraper`.

The scraping process was configured to retrieve 2,000 reviews using English as the language parameter and Indonesia as the country parameter.

The collected data includes review content, ratings, reviewer information, and developer responses.

## 2. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was conducted to understand the characteristics of the collected reviews.

The analysis includes:

- Examining dataset structure and data types.
- Checking missing values.
- Analyzing rating distribution.
- Identifying the most frequent words for each rating.
- Detecting words that are not commonly recognized in English.

### Rating Distribution

The rating distribution shows that the dataset is imbalanced, with 5-star reviews representing the majority.

| Rating | Number of Reviews |
|---|---:|
| 1 Star | 310 |
| 2 Stars | 53 |
| 3 Stars | 54 |
| 4 Stars | 117 |
| 5 Stars | 1,466 |
| **Total** | **2,000** |

### Dominant Words

The most frequent words were identified separately for each rating category using basic text cleaning and tokenization.

Some commonly occurring words include:

- Rating 1: `i`, `game`, `the`
- Rating 2: `i`, `the`, `game`
- Rating 3: `the`, `game`, `is`
- Rating 4: `game`, `i`, `the`
- Rating 5: `game`, `i`, `the`

### Non-Standard Word Detection

The project also identifies words that are not commonly recognized in English using the `wordfreq` library.

Examples include:

- Gaming-related terms: `pubgm`, `krafton`, `erangel`, `vikendi`.
- Informal expressions: `tolong`, `bohat`, `krna`, `dikit`.
- Abbreviations: `codm`, `freefire`.

This analysis helps identify informal expressions and game-specific vocabulary found in user reviews.

---

## 3. Text Preprocessing

Text preprocessing was performed to clean and standardize the review text before modeling.

The preprocessing pipeline consists of:

1. **Data Cleaning:** Converting text to lowercase, removing non-ASCII characters, punctuation, numbers, and unnecessary symbols.
2. **Contraction Expansion:** Expanding English contractions into their complete forms, such as `don't` into `do not`.
3. **Tokenization:** Splitting review text into individual words using NLTK.
4. **Slang Normalization:** Converting informal expressions into standard English using a custom slang dictionary.
5. **Custom Stopword Removal:** Removing common English stopwords while preserving negation words such as `not`, `no`, and `nor`.
6. **Part-of-Speech (POS) Tagging:** Identifying the grammatical category of each word.
7. **Lemmatization:** Converting words into their base forms using WordNetLemmatizer.

The final processed tokens are used as input for the text representation stage.

---

## 4. Text Representation

Two text representation methods were implemented to transform review text into numerical features.

### TF-IDF (Term Frequency-Inverse Document Frequency)

TF-IDF represents the importance of words within individual documents relative to the entire dataset.

The implementation uses:

```python
TfidfVectorizer(max_features=5000)
```

The resulting vectors are used as input features for the Machine Learning models.

### Word2Vec

Word2Vec generates numerical word embeddings based on the surrounding words in a text corpus.

The model was trained using the following configuration:

```python
Word2Vec(
    vector_size=100,
    window=5,
    min_count=2,
    workers=4
)
```

Since Word2Vec produces a vector for each word, average word embeddings are calculated to obtain a single vector representing each review.

These document vectors are then used as input for the Machine Learning models.

---

## 5. Machine Learning

Two Machine Learning algorithms were implemented and evaluated using both TF-IDF and Word2Vec representations.

### Data Splitting

The dataset was divided into training and testing sets:

| Dataset | Percentage |
|---|---:|
| Training | 80% |
| Testing | 20% |
| Random State | 42 |

### Random Forest

Random Forest was implemented as a classification algorithm using multiple decision trees.

Hyperparameter tuning was performed using GridSearchCV with the following parameters:

- `n_estimators`: [100, 200]
- `max_depth`: [10, None]

### Support Vector Machine (SVM)

SVM was used to classify review ratings by finding an optimal decision boundary between classes.

Hyperparameter tuning was performed using GridSearchCV with:

- `C`: [0.1, 1]
- `kernel`: ['linear', 'rbf']

Both algorithms were evaluated using baseline and tuned configurations.

---

## 6. Deep Learning

An LSTM-based neural network was developed using TensorFlow and Keras to predict review ratings.

The model uses an Embedding Layer to transform token sequences into dense vector representations before processing them through an LSTM layer.

### Model Architecture

```text
Input Review
     ↓
Tokenization
     ↓
Sequence Padding (100)
     ↓
Embedding Layer (100)
     ↓
LSTM Layer (64)
     ↓
Dense Layer (32, ReLU)
     ↓
Output Layer (5, Softmax)
```

### Training Configuration

- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Batch Size: 32
- Baseline Epochs: 20
- Maximum Vocabulary Size: 5,000

### Hyperparameter Tuning

The model was tuned by experimenting with two hyperparameters:

- Embedding Dimension: [50, 100]
- LSTM Units: [32, 64]

The best configuration was selected based on test accuracy.

---

## 7. Model Performance Evaluation

All classification models were evaluated using four performance metrics:

- **Accuracy:** Measures the proportion of correctly predicted ratings.
- **Precision:** Measures the proportion of correct positive predictions.
- **Recall:** Measures the proportion of actual positive instances correctly identified.
- **F1-score:** Represents the harmonic mean of precision and recall.

### Model Comparison

The following table presents the evaluation results obtained from the experiments.

| Text Representation | Model | Configuration | Accuracy | F1-score |
|---|---|---|---:|---:|
| TF-IDF | Random Forest | Baseline | 77.00% | 70.75% |
| TF-IDF | Random Forest | Tuned | **78.00%** | **71.90%** |
| TF-IDF | SVM | Baseline | 77.00% | 69.92% |
| TF-IDF | SVM | Tuned | 77.25% | 71.18% |
| Word2Vec | Random Forest | Baseline | 74.00% | 65.10% |
| Word2Vec | Random Forest | Tuned | 74.25% | 64.81% |
| Word2Vec | SVM | Baseline | 73.50% | 62.27% |
| Word2Vec | SVM | Tuned | 73.50% | 62.27% |
| Word2Vec | LSTM | Baseline | 72.75% | 70.75% |
| Word2Vec | LSTM | Tuned | 75.00% | 67.78% |

*Note: The LSTM model uses token sequences and its own trainable Embedding Layer. The Word2Vec label in the experiment summary refers to the Deep Learning experiment category in the notebook.*

### Best Model

The best-performing model was **TF-IDF combined with Tuned Random Forest**, achieving:

| Metric | Score |
|---|---:|
| Accuracy | 78.00% |
| Precision | 67.92% |
| Recall | 78.00% |
| F1-score | 71.90% |

The results indicate that TF-IDF combined with Random Forest provides the strongest overall performance among the evaluated model configurations.

---

## 8. Handling Class Imbalance

The dataset contains a significant imbalance in rating distribution, particularly because 5-star reviews dominate the dataset.

To investigate the impact of this imbalance, two techniques were applied:

### SMOTE (Synthetic Minority Oversampling Technique)

SMOTE was applied to the training data of the Machine Learning models to generate synthetic samples for minority rating classes.

The technique was tested on:

- TF-IDF + Random Forest
- TF-IDF + SVM
- Word2Vec + Random Forest
- Word2Vec + SVM

### Class Weight

Class Weight was applied to the LSTM model to assign different weights to rating classes based on their distribution.

This approach aims to reduce the influence of majority classes during model training.

### Results After Handling Imbalance

| Text Representation | Model | Technique | Accuracy | F1-score |
|---|---|---|---:|---:|
| TF-IDF | Random Forest | SMOTE | 70.00% | 64.45% |
| TF-IDF | SVM | SMOTE | 65.00% | 41.81% |
| Word2Vec | Random Forest | SMOTE | 65.50% | 64.45% |
| Word2Vec | SVM | SMOTE | 33.50% | 41.81% |
| Deep Learning | LSTM | Class Weight | 59.50% | 63.71% |

The results show that handling class imbalance did not improve the overall performance of the models in this experiment.

The original TF-IDF + Tuned Random Forest model remained the best-performing configuration.

---

## 🔍 Key Findings

The main findings from this project are:

1. A total of 2,000 PUBG Mobile reviews were collected from the Google Play Store.
2. The dataset has an imbalanced rating distribution, with 5-star reviews dominating the data.
3. Text preprocessing helps standardize review content while preserving important negation words.
4. TF-IDF and Word2Vec provide different approaches to representing review text numerically.
5. Random Forest performs better when combined with TF-IDF compared to the other evaluated configurations.
6. Hyperparameter tuning improves the performance of the TF-IDF + Random Forest model.
7. The LSTM model provides another approach to predicting ratings using sequential text representations.
8. SMOTE and Class Weight do not consistently improve the overall classification performance.
9. TF-IDF + Tuned Random Forest achieves the best result with 78% accuracy and a 71.90% F1-score.

---

## 🛠️ Technologies & Libraries
- Programming Language: Python
- Data Collection: `google-play-scraper`
- Data Processing: `pandas`, `numpy`, `re`, `collections`
- Data Visualization: `matplotlib`
- Text Processing: `nltk`, `wordfreq`, `gensim`
- Machine Learning: `scikit-learn`, `imbalanced-learn`
- Deep Learning: `TensorFlow`, `Keras`
- Development Environment: Google Colab

---

## 📁 Repository Structure

```bash
PUBG-Mobile-Review-Rating-Prediction/
│
├── MID.ipynb
├── pubg_mobile_reviews.csv
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/sannzy/PUBG-Mobile-Reviews-Text-Mining.git

cd PUBG-Mobile-Review-Rating-Prediction
```

### 2. Install Required Libraries

```bash
pip install pandas numpy matplotlib
pip install google-play-scraper
pip install nltk wordfreq gensim
pip install scikit-learn imbalanced-learn
pip install tensorflow
```

### 3. Open the Notebook

```bash
jupyter notebook MID.ipynb
```

Run the notebook cells sequentially to reproduce the data collection, exploratory analysis, preprocessing, model training, and evaluation processes.

---

## 📝 Conclusion

This project demonstrates an end-to-end Text Mining workflow for predicting PUBG Mobile user ratings based on Google Play Store reviews.

By comparing TF-IDF and Word2Vec representations across Random Forest, SVM, and LSTM-based classification models, the project explores different approaches to processing and classifying review text.

The experimental results show that TF-IDF combined with Tuned Random Forest achieves the best overall performance. Furthermore, the imbalance handling experiments indicate that applying SMOTE or Class Weight does not necessarily improve model performance.

Overall, this project highlights the importance of text representation, model selection, and data distribution in developing text classification systems.

---

*Developed as part of a Text Mining course project at BINUS University.*
