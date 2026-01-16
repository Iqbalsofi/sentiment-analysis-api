# 🔮 Sentiment Analysis API

Real-time sentiment classification API with interactive web demo.

## 🎯 Features

- **REST API**: FastAPI backend with automatic OpenAPI docs
- **Sentiment Classification**: Positive/Negative/Neutral with confidence scores
- **Batch Processing**: Analyze multiple texts in one request
- **Interactive Demo**: Beautiful web UI with real-time predictions
- **Production-Ready**: CORS enabled, health checks, error handling

## 🛠️ Tech Stack

### Backend
- **FastAPI**: Modern Python web framework
- **Pydantic**: Data validation
- **Uvicorn**: ASGI server

### Frontend
- **Vanilla JS**: No framework overhead
- **CSS3**: Gradient design with smooth animations
- **Responsive**: Works on all devices

## 🚀 Live Demo

**[Try the Demo →](https://iqbalsofi.github.io/sentiment-analysis-api/demo.html)**

## 📡 API Endpoints

### POST /analyze
Analyze sentiment of single text

**Request:**
```json
{
  "text": "I love this product!"
}
```

**Response:**
```json
{
  "text": "I love this product!",
  "sentiment": "positive",
  "confidence": 0.85,
  "scores": {
    "positive": 0.85,
    "neutral": 0.10,
    "negative": 0.05
  }
}
```

### POST /batch
Analyze multiple texts

**Request:**
```json
{
  "texts": ["Great product!", "Terrible service"]
}
```

### GET /health
Health check endpoint

### GET /docs
Interactive API documentation (Swagger UI)

## 💻 Local Development

```bash
# Clone repository
git clone https://github.com/iqbalsofi/sentiment-analysis-api.git
cd sentiment-analysis-api

# Install dependencies
pip install -r requirements.txt

# Run API server
uvicorn main:app --reload

# Access API at http://localhost:8000
# View docs at http://localhost:8000/docs
```

## 🔧 ML Engineering Skills Demonstrated

- **API Development**: FastAPI with auto-generated docs
- **Model Deployment**: Production-ready inference endpoint
- **Error Handling**: HTTP exceptions, input validation
- **CORS Configuration**: Cross-origin request handling
- **Batch Processing**: Efficient multi-text analysis
- **Data Models**: Pydantic for request/response validation
- **Health Checks**: Application monitoring endpoint

## 🧠 ML Model (Production Version)

For production deployment, the rule-based analyzer would be replaced with:

```python
from transformers import pipeline

# Load fine-tuned BERT model
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def analyze_sentiment(text):
    result = classifier(text)[0]
    return {
        "sentiment": result['label'].lower(),
        "confidence": result['score']
    }
```

**Model**: DistilBERT fine-tuned on SST-2  
**Framework**: HuggingFace Transformers + PyTorch  
**Performance**: ~95% accuracy on benchmark

## 🎨 Demo Features

- Real-time sentiment prediction
- Confidence scores visualization
- Score breakdown (positive/neutral/negative)
- Example texts for quick testing
- Responsive gradient UI
- Smooth animations

## 📝 Author

**Iqbal Maqbool Sofi**  
Data Scientist | ML Engineer | 3 years MNC experience  
[Portfolio](https://iqbalsofi.github.io/Portfolio_Iqbal/) | [LinkedIn](https://linkedin.com/in/iqbalsofi)

## 📄 License

MIT License

---

*Built as a flagship project to demonstrate ML Engineering and API development skills*
