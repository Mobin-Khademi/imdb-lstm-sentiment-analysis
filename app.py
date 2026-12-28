
import streamlit as st
import torch
import torch.nn as nn
import json
import re
import matplotlib.pyplot as plt

from pathlib import Path
from torch.nn.utils.rnn import pack_padded_sequence


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="IMDb Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)


# =====================================================
# 2. DEVICE CONFIGURATION
# =====================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================================
# 3. MODEL ARCHITECTURE
# =====================================================

class ImprovedIMDbLSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=128,
        dropout=0.5,
        padding_idx=0
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=padding_idx
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):

        embedded = self.embedding(x)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, (hidden, cell) = self.lstm(packed)

        final_hidden = hidden[-1]

        dropped = self.dropout(final_hidden)

        logits = self.fc(dropped)

        return logits.squeeze(1)


# =====================================================
# 4. PATH CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "saved_model" / "final_imdb_lstm.pt"

VOCAB_PATH = BASE_DIR / "saved_model" / "vocab.json"


# =====================================================
# 5. LOAD MODEL AND VOCABULARY
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not VOCAB_PATH.exists():
        raise FileNotFoundError(
            f"Vocabulary file not found: {VOCAB_PATH}"
        )

    # Only load trusted checkpoints created by this project.
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        vocab = json.load(file)

    config = checkpoint["model_config"]

    model = ImprovedIMDbLSTM(**config).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    preprocessing = checkpoint["preprocessing_config"]

    threshold = checkpoint["decision_threshold"]

    return (
        model,
        vocab,
        preprocessing,
        threshold
    )


# =====================================================
# 6. LOAD APPLICATION RESOURCES
# =====================================================

try:

    model, vocab, preprocessing, THRESHOLD = load_model()

    MAX_LEN = preprocessing["max_len"]

    PAD_ID = preprocessing["pad_id"]

    UNK_ID = preprocessing["unk_id"]

    MODEL_LOADED = True

except Exception as error:

    MODEL_LOADED = False

    st.error(
        f"Model loading failed: {error}"
    )

    st.stop()


# =====================================================
# 7. TEXT PREPROCESSING
# =====================================================

def clean_text(text):

    text = re.sub(
        r"<br\s*/?>",
        " ",
        text,
        flags=re.IGNORECASE
    )

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def tokenize(text):

    return re.findall(
        r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]",
        text.lower()
    )


def encode_text(text):

    tokens = tokenize(text)

    sequence = [
        vocab.get(token, UNK_ID)
        for token in tokens
    ]

    sequence = sequence[:MAX_LEN]

    return sequence, tokens[:MAX_LEN]


# =====================================================
# 8. SENTIMENT PREDICTION
# =====================================================

def predict_sentiment(text):

    cleaned_text = clean_text(text)

    sequence, tokens = encode_text(cleaned_text)

    if len(sequence) == 0:
        return None

    X = torch.tensor(
        [sequence],
        dtype=torch.long
    ).to(DEVICE)

    lengths = torch.tensor(
        [len(sequence)],
        dtype=torch.long
    )

    with torch.inference_mode():

        logits = model(X, lengths)

        positive_probability = torch.sigmoid(
            logits
        ).item()

    if positive_probability >= THRESHOLD:

        sentiment = "Positive"

        score = positive_probability

    else:

        sentiment = "Negative"

        score = 1 - positive_probability

    unknown_count = sum(
        1 for token in tokens
        if vocab.get(token, UNK_ID) == UNK_ID
    )

    return {
        "sentiment": sentiment,
        "positive_probability": positive_probability,
        "negative_probability": 1 - positive_probability,
        "score": score,
        "token_count": len(sequence),
        "unknown_count": unknown_count
    }


# =====================================================
# 9. CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #9CA3AF;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .result-card {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin-top: 20px;
        border: 1px solid rgba(128,128,128,0.25);
    }

    .positive {
        background-color: rgba(22,163,74,0.10);
    }

    .negative {
        background-color: rgba(220,38,38,0.10);
    }

    .result-title {
        font-size: 30px;
        font-weight: 800;
    }

    .result-score {
        font-size: 35px;
        font-weight: 800;
    }

    .footer {
        text-align: center;
        color: #9CA3AF;
        font-size: 13px;
        margin-top: 40px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 10. APPLICATION HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🎬 IMDb Sentiment Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
    Deep Learning based Movie Review Classification
    <br>
    Powered by PyTorch and Improved LSTM
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 11. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("About the Model")

    st.write(
        "This application uses a trained LSTM "
        "network to classify movie reviews."
    )

    st.divider()

    st.subheader("Model Information")

    st.write("**Architecture:** Improved LSTM")

    st.write("**Optimizer:** Adam")

    st.write("**Embedding Dimension:** 128")

    st.write("**Hidden Dimension:** 128")

    st.write("**Vocabulary Size:**", len(vocab))

    st.write("**Maximum Length:**", MAX_LEN)

    st.write("**Threshold:**", f"{THRESHOLD:.4f}")

    st.divider()

    st.write("**Execution Device:**")

    st.code(str(DEVICE))

    if DEVICE.type == "cuda":

        st.success(
            torch.cuda.get_device_name(0)
        )

    else:

        st.info("Running on CPU")


# =====================================================
# 12. USER INPUT
# =====================================================

st.subheader("Enter Your Movie Review")

st.write(
    "Write or paste an English movie review below."
)

review = st.text_area(
    label="Movie Review",
    placeholder=(
        "Example: The movie was absolutely amazing. "
        "The acting and storyline were incredible..."
    ),
    height=200,
    max_chars=20000,
    label_visibility="collapsed"
)

analyze_button = st.button(
    "🔍 Analyze Sentiment",
    use_container_width=True,
    type="primary"
)


# =====================================================
# 13. ANALYSIS
# =====================================================

if analyze_button:

    if not review.strip():

        st.warning(
            "Please enter a movie review first."
        )

    else:

        with st.spinner("Analyzing your review..."):

            result = predict_sentiment(review)

        if result is None:

            st.warning(
                "The entered text does not contain valid tokens."
            )

        else:

            st.divider()

            st.subheader("Analysis Result")

            sentiment = result["sentiment"]

            score = result["score"]

            if sentiment == "Positive":

                st.markdown(
                    f"""
                    <div class="result-card positive">

                        <div class="result-title">
                            😊 Positive Review
                        </div>

                        <div class="result-score">
                            {score * 100:.2f}%
                        </div>

                        <div>
                            Predicted class score
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    f"""
                    <div class="result-card negative">

                        <div class="result-title">
                            😞 Negative Review
                        </div>

                        <div class="result-score">
                            {score * 100:.2f}%
                        </div>

                        <div>
                            Predicted class score
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # =========================================
            # PROBABILITY CHART
            # =========================================

            st.subheader("Class Probabilities")

            st.write(
                "The model's sigmoid output for each class:"
            )

            st.progress(
                result["positive_probability"],
                text=(
                    "Positive: "
                    f"{result['positive_probability'] * 100:.2f}%"
                )
            )

            st.progress(
                result["negative_probability"],
                text=(
                    "Negative: "
                    f"{result['negative_probability'] * 100:.2f}%"
                )
            )

            # =========================================
            # REVIEW INFORMATION
            # =========================================

            st.divider()

            st.subheader("Review Information")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Token Count",
                result["token_count"]
            )

            col2.metric(
                "Unknown Tokens",
                result["unknown_count"]
            )

            col3.metric(
                "Threshold",
                f"{THRESHOLD:.4f}"
            )

            if result["token_count"] == MAX_LEN:

                st.caption(
                    "The review reached the maximum sequence length. "
                    "Tokens after position 600 were truncated."
                )

            st.caption(
                "The displayed scores are model probabilities, "
                "not necessarily calibrated confidence values."
            )


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">

    IMDb Movie Review Sentiment Analysis

    <br>

    Built with Python, PyTorch, LSTM and Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
