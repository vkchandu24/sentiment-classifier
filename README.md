# Sentiment Analysis: Logistic Regression vs DistilBERT

A sentiment classification project that compares a traditional ML baseline against a fine-tuned transformer model on the IMDB movie review dataset, deployed as a REST API.

## Results

| Model | Accuracy |
|-------|----------|
| TF-IDF + Logistic Regression | 87.92% |
| DistilBERT (fine-tuned) | 88.60% |

> DistilBERT was trained on 2,000 samples vs 25,000 for the baseline, demonstrating strong performance with significantly less data.

## Project Structure

## Setup

```bash
pip install scikit-learn datasets transformers torch fastapi uvicorn pandas numpy accelerate
```

## Run the Models

```bash
# Explore the dataset
python data_explore.py

# Train the baseline
python baseline_model.py

# Fine-tune DistilBERT
python transformer_model.py
```

## Run the API

```bash
uvicorn api:app --reload
```

Then go to `http://127.0.0.1:8000/docs` to test it interactively.

## Example API Request

```json
POST /predict
{
  "text": "This movie was absolutely incredible. The acting was superb and I was on the edge of my seat the entire time."
}
```

## Example Response

```json
{
  "sentiment": "Positive",
  "confidence": 98.61
}
```

## Tech Stack

- Python
- scikit-learn
- HuggingFace Transformers
- PyTorch
- FastAPI
- IMDB Dataset