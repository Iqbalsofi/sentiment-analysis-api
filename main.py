# Sentiment Analysis API

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict
import uvicorn

# For demo purposes, using a simple rule-based sentiment analyzer
# In production, this would use a fine-tuned BERT model
import re

app = FastAPI(
    title="Sentiment Analysis API",
    description="Real-time sentiment classification API for text analysis",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class TextRequest(BaseModel):
    text: str

class BatchRequest(BaseModel):
    texts: List[str]

class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    scores: Dict[str, float]

# Simple sentiment lexicon (demo version)
POSITIVE_WORDS = {
    'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 
    'love', 'best', 'perfect', 'awesome', 'happy', 'beautiful', 'brilliant'
}

NEGATIVE_WORDS = {
    'bad', 'terrible', 'horrible', 'awful', 'worst', 'hate', 'poor',
    'disappointing', 'useless', 'sad', 'angry', 'disgusting', 'pathetic'
}

def analyze_sentiment(text: str) -> SentimentResponse:
    """
    Analyze sentiment of input text
    
    In production, this would use:
    - Fine-tuned BERT (HuggingFace transformers)
    - PyTorch for model inference
    - Proper preprocessing pipeline
    
    For demo, using rule-based analysis
    """
    text_lower = text.lower()
    words = re.findall(r'\w+', text_lower)
    
    positive_count = sum(1 for word in words if word in POSITIVE_WORDS)
    negative_count = sum(1 for word in words if word in NEGATIVE_WORDS)
    
    total = positive_count + negative_count
    
    if total == 0:
        sentiment = "neutral"
        confidence = 0.5
        scores = {"positive": 0.33, "neutral": 0.5, "negative": 0.17}
    elif positive_count > negative_count:
        sentiment = "positive"
        confidence = positive_count / (total + 1)
        scores = {
            "positive": 0.6 + (confidence * 0.3),
            "neutral": 0.2,
            "negative": 0.2 - (confidence * 0.1)
        }
    else:
        sentiment = "negative"
        confidence = negative_count / (total + 1)
        scores = {
            "positive": 0.2 - (confidence * 0.1),
            "neutral": 0.2,
            "negative": 0.6 + (confidence * 0.3)
        }
    
    return SentimentResponse(
        text=text,
        sentiment=sentiment,
        confidence=round(confidence, 3),
        scores={k: round(v, 3) for k, v in scores.items()}
    )

@app.get("/")
def root():
    return {
        "message": "Sentiment Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "/analyze": "POST - Analyze single text",
            "/batch": "POST - Analyze multiple texts",
            "/health": "GET - Health check",
            "/docs": "GET - API documentation"
        }
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "rule-based-v1"}

@app.post("/analyze", response_model=SentimentResponse)
def analyze(request: TextRequest):
    """Analyze sentiment of a single text"""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    return analyze_sentiment(request.text)

@app.post("/batch")
def batch_analyze(request: BatchRequest):
    """Analyze sentiment of multiple texts"""
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")
    
    results = [analyze_sentiment(text) for text in request.texts]
    
    return {
        "count": len(results),
        "results": results
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
