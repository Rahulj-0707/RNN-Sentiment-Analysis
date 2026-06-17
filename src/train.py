import os
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    SimpleRNN,
    Dense
)

from tensorflow.keras.callbacks import EarlyStopping

print("=" * 60)
print("RNN Sentiment Analysis Training")
print("=" * 60)

# ==================================================
# Dataset Path
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "Dataset",
    "reviews_dataset_500.xlsx"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "Model"
)

os.makedirs(MODEL_DIR, exist_ok=True)

print("\nDataset Path:")
print(DATASET_PATH)

# ==================================================
# Load Dataset
# ==================================================

try:
    df = pd.read_excel(
        DATASET_PATH,
        engine="openpyxl"
    )

except Exception as e:
    print("\nError Loading Dataset:")
    print(e)
    exit()

print("\nDataset Loaded Successfully")
print("Dataset Shape :", df.shape)

# ==================================================
# Features and Labels
# ==================================================

reviews = df["review"].astype(str)
labels = df["sentiment"].astype(int)

# ==================================================
# Tokenization
# ==================================================

tokenizer = Tokenizer(
    num_words=5000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(reviews)

sequences = tokenizer.texts_to_sequences(
    reviews
)

max_length = 20

X = pad_sequences(
    sequences,
    maxlen=max_length,
    padding="post",
    truncating="post"
)

y = np.array(labels)

print("\nVocabulary Size :",
      len(tokenizer.word_index))

# ==================================================
# Train Test Split
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==================================================
# Build Model
# ==================================================

vocab_size = len(tokenizer.word_index) + 1

model = Sequential()

model.add(
    Embedding(
        input_dim=vocab_size,
        output_dim=32
    )
)

model.add(
    SimpleRNN(
        units=32,
        activation="tanh"
    )
)

model.add(
    Dense(
        16,
        activation="relu"
    )
)

model.add(
    Dense(
        1,
        activation="sigmoid"
    )
)

# ==================================================
# Compile
# ==================================================

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary")
model.summary()

# ==================================================
# Training
# ==================================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_split=0.20,
    epochs=20,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# ==================================================
# Evaluation
# ==================================================

predictions = model.predict(
    X_test,
    verbose=0
)

predictions = (
    predictions > 0.5
).astype(int)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

print("\nAccuracy :", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix")
print(confusion_matrix(
    y_test,
    predictions
))

print("\nClassification Report")
print(
    classification_report(
        y_test,
        predictions
    )
)

# ==================================================
# Save Model
# ==================================================

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "sentiment_model.keras"
)

TOKENIZER_PATH = os.path.join(
    MODEL_DIR,
    "tokenizer.pkl"
)

model.save(MODEL_PATH)

with open(
    TOKENIZER_PATH,
    "wb"
) as file:

    pickle.dump(
        tokenizer,
        file
    )

print("\nModel Saved Successfully")
print("Model Path :", MODEL_PATH)

print("\nTokenizer Saved Successfully")
print("Tokenizer Path :", TOKENIZER_PATH)

print("\nTraining Completed")

