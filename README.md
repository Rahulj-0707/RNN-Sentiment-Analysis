# RNN Sentiment Analysis using TensorFlow

## Project Overview

This project implements a Sentiment Analysis system using a Recurrent Neural Network (RNN) built with TensorFlow and Keras. The model classifies customer reviews as Positive or Negative based on the text entered by the user.

The project demonstrates the complete Deep Learning workflow including data preprocessing, tokenization, sequence padding, model training, evaluation, model saving, and real-time sentiment prediction.

---

## Features

* Text preprocessing using Tokenization
* Sequence Padding
* Embedding Layer
* SimpleRNN Architecture
* Binary Sentiment Classification
* Model Saving and Loading
* Real-Time User Prediction
* Accuracy Evaluation
* Confusion Matrix
* Classification Report

---

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Pandas
* Scikit-Learn
* OpenPyXL

---

## Project Structure

```text
RNN Sentiment Analysis
│
├── Dataset
│   └── reviews_dataset_500.xlsx
│
├── Model
│   ├── sentiment_model.keras
│   └── tokenizer.pkl
│
├── src
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
└── README.md
```

---

## Dataset

The dataset contains 500 customer reviews.

Columns:

| Column    | Description                |
| --------- | -------------------------- |
| review    | Customer review text       |
| sentiment | 1 = Positive, 0 = Negative |

---

## Model Architecture

```text
Input Review
      ↓
Tokenization
      ↓
Padding
      ↓
Embedding Layer
      ↓
SimpleRNN Layer
      ↓
Dense Layer
      ↓
Sigmoid Activation
      ↓
Positive / Negative
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/RNN-Sentiment-Analysis.git
```

Move into project directory:

```bash
cd RNN-Sentiment-Analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Training the Model

Run:

```bash
python src/train.py
```

The trained model and tokenizer will be saved inside the Model folder.

---

## Predicting Sentiment

Run:

```bash
python src/predict.py
```

Example:

Input:

```text
Food was excellent and service was amazing
```

Output:

```text
Prediction Score: 0.98
Sentiment: Positive
```

Input:

```text
Worst experience ever
```

Output:

```text
Prediction Score: 0.02
Sentiment: Negative
```

---

## Results

The model is capable of classifying customer reviews into positive and negative sentiments using an RNN-based architecture.

Evaluation Metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

---

## Learning Outcomes

Through this project, the following concepts were implemented:

* Natural Language Processing (NLP)
* Text Tokenization
* Sequence Padding
* Word Embeddings
* Recurrent Neural Networks (RNN)
* Binary Classification
* Deep Learning Model Evaluation

---

## Future Improvements

* Use IMDb Movie Review Dataset
* Replace SimpleRNN with LSTM
* Add Streamlit Web Application
* Deploy on Cloud Platform
* Increase Dataset Size
* Add Graphical Visualizations

---

## Author

Rahul Jadhav

MCA Student | Machine Learning & Deep Learning Enthusiast
