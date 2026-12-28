# IMDb Movie Review Sentiment Analysis using PyTorch LSTM

A deep learning project for binary sentiment classification of IMDb movie reviews using PyTorch and Long Short-Term Memory (LSTM) networks.

The model analyzes movie reviews and predicts whether their sentiment is **Positive** or **Negative**.

## Project Overview

Sentiment analysis is a Natural Language Processing (NLP) task that aims to identify the emotional polarity of text.

In this project, an LSTM-based neural network is trained on the IMDb Large Movie Review Dataset to classify movie reviews into two categories:

- **Positive (1)**
- **Negative (0)**

Unlike traditional machine learning approaches, the LSTM network processes sequences of words and learns contextual information and dependencies between tokens.

## Dataset

This project uses the **IMDb Large Movie Review Dataset**, containing labeled movie reviews.

| Dataset | Positive | Negative | Total |
|---|---:|---:|---:|
| Original Training Set | 12,500 | 12,500 | 25,000 |
| Test Set | 12,500 | 12,500 | 25,000 |

The original training data was cleaned and divided into training and validation subsets.

After duplicate removal and train-test overlap handling:

| Split | Samples |
|---|---:|
| Training | 19,824 |
| Validation | 4,957 |
| Test | 25,000 |

The original test set was preserved for final evaluation.

The unlabeled reviews in the dataset were not used for supervised training.

## Project Workflow

The project follows these main steps:

1. **Exploratory Data Analysis (EDA)**
   - Dataset structure and class distribution
   - Review length analysis
   - Duplicate review detection
   - HTML artifact inspection
   - Examination of review samples

2. **Data Cleaning and Preprocessing**
   - HTML line-break removal
   - Lowercase conversion
   - Whitespace normalization
   - Tokenization
   - Vocabulary construction

3. **Text Encoding**
   - Vocabulary size: 30,000
   - Minimum token frequency: 2
   - Special tokens: `<PAD>` and `<UNK>`
   - Maximum sequence length: 600
   - Padding and truncation

4. **Model Development**
   - Baseline LSTM
   - Bidirectional LSTM (BiLSTM)
   - Improved LSTM with stronger regularization

5. **Model Training and Optimization**
   - Adam
   - RMSprop
   - SGD
   - Early stopping
   - Gradient clipping
   - Weight decay

6. **Model Evaluation**
   - Accuracy
   - Precision
   - Recall
   - Specificity
   - F1-score
   - ROC-AUC
   - Confusion Matrix
   - ROC Curve

## Model Architecture

The final model is an improved one-layer LSTM network implemented using PyTorch.

| Layer | Configuration |
|---|---|
| Embedding | 30,000 vocabulary size, 128 dimensions |
| LSTM | 128 hidden units |
| Dropout | 0.5 |
| Fully Connected | 128 → 1 |
| Output | Binary classification |

**Training configuration:**

- Loss Function: `BCEWithLogitsLoss`
- Optimizer: Adam
- Learning Rate: 0.001
- Weight Decay: 0.0001
- Batch Size: 32
- Maximum Epochs: 15
- Early Stopping Patience: 3
- Gradient Clipping: 1.0

The model uses packed sequences to avoid unnecessary computation on padded tokens.

## Optimizer Comparison

Three optimizers were evaluated using the same model architecture and initial weights.

| Optimizer | Best Validation Loss | Best Epoch |
|---|---:|---:|
| Adam | 0.2982 | 9 |
| RMSprop | 0.3088 | 7 |
| SGD | 0.3832 | 15 |

Adam achieved the lowest validation loss among the tested configurations and was selected for the final model.

## Final Test Results

The final model was evaluated on the original test set using a decision threshold selected from the validation set.

<details>
<summary>Evaluation metrics</summary>

| Metric | Score |
|---|---:|
| Accuracy | 88.29% |
| Precision | 87.04% |
| Recall | 89.98% |
| Specificity | 86.60% |
| F1-Score | 88.48% |
| ROC-AUC | 95.21% |

</details>

### Confusion Matrix

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 10,825 | 1,675 |
| Actual Positive | 1,253 | 11,247 |

The model correctly classified 22,072 out of 25,000 test reviews.

### Visualizations

The notebook includes the following evaluation plots:

- Training and Validation Loss
- Training and Validation Accuracy
- Confusion Matrix
- ROC Curve

## Streamlit Application

A simple web interface was developed using Streamlit to make predictions with the trained model.

The application allows users to:

- Enter an IMDb movie review.
- Predict whether the review is positive or negative.
- View positive and negative probabilities.
- Inspect the number of tokens and unknown tokens.
- See the decision threshold used by the model.

### Run the Application

```bash
streamlit run app.py
```

Make sure the trained model files are available in the `saved_model` directory.

## Installation

Clone the repository:

```bash
git clone https://github.com/Mobin-Khademi/imdb-lstm-sentiment-analysis.git
```

Navigate to the project directory:

```bash
cd imdb-lstm-sentiment-analysis
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build compatible with your CUDA environment. Refer to the official PyTorch installation instructions:

https://pytorch.org/get-started/locally/

## Project Structure

```text
IMDb-LSTM-Sentiment-Analysis/
│
├── aclImdb/
│   └── (Dataset - not included in this repository)
│
├── saved_model/
│   ├── final_imdb_lstm.pt
│   └── vocab.json
│
├── image/
│   ├── accuracy_curve.png
│   ├── confusion_matrix.png
│   └── loss_curve.png
│   └── roc_curve.png
│
├── main.ipynb
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

Although the model achieves good classification performance, some limitations remain:

- The tokenizer is designed primarily for English text.
- Truncation may remove information from long reviews.
- Sarcasm, irony, and complex contextual expressions can be difficult to classify.
- The model uses a fixed vocabulary and maps unseen words to the `<UNK>` token.
- The decision threshold may affect the balance between precision and recall.

## Future Improvements

Possible future improvements include:

- Using pretrained word embeddings.
- Experimenting with deeper or attention-based architectures.
- Testing Transformer-based models such as BERT.
- Improving text preprocessing and handling of long reviews.
- Further hyperparameter optimization.

## Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook

## Author

**Mobin Khademi**

Deep Learning Project — IMDb Movie Review Sentiment Analysis

---

*This project was developed for educational purposes as part of a Deep Learning course.*
