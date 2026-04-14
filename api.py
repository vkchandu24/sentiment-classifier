# api.py
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch

app = FastAPI()

# Load model and tokenizer
print("Loading model...")
tokenizer = DistilBertTokenizer.from_pretrained("models/distilbert")
model = DistilBertForSequenceClassification.from_pretrained("models/distilbert")
model.eval()

class ReviewRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request: ReviewRequest):
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_class].item()

    label = "Positive" if predicted_class == 1 else "Negative"
    return {
        "sentiment": label,
        "confidence": round(confidence * 100, 2)
    }

@app.get("/")
def root():
    return {"message": "Sentiment Analysis API is running"}