import os
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==================================================
# Paths
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "Model",
    "sentiment_model.keras"
)

TOKENIZER_PATH = os.path.join(
    BASE_DIR,
    "Model",
    "tokenizer.pkl"
)

# ==================================================
# Check Files
# ==================================================

if not os.path.exists(MODEL_PATH):
    print(f"\nModel file not found:\n{MODEL_PATH}")
    exit()

if not os.path.exists(TOKENIZER_PATH):
    print(f"\nTokenizer file not found:\n{TOKENIZER_PATH}")
    exit()

# ==================================================
# Load Model and Tokenizer
# ==================================================

model = load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as file:
    tokenizer = pickle.load(file)

max_length = 20

# ==================================================
# Prediction Loop
# ==================================================

print("=" * 60)
print("RNN Sentiment Analysis")
print("=" * 60)

while True:

    review = input("\nEnter Review (type quit to exit): ")

    if review.lower() == "quit":
        print("\nProgram Closed")
        break

    sequence = tokenizer.texts_to_sequences([review])

    padded = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded,
        verbose=0
    )

    score = prediction[0][0]

    print(f"\nPrediction Score: {score:.4f}")

    if score >= 0.5:
        print("Sentiment: Positive 😊")
    else:
        print("Sentiment: Negative 😞")