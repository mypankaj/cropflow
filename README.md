# 🌾 CropFlow - AI-Powered Farm Management System

> An intelligent agricultural companion that combines Machine Learning predictions with Gemini AI explanations to help Indian farmers make better farming decisions.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)
![Gemini AI](https://img.shields.io/badge/Gemini-2.5--flash-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

### 🤖 AI-Powered Analysis
- **Single Comprehensive API Call**: Farm Advisor + Weather + Deep Analysis in one 10K token response
- **ML Predictions**: Water requirement, Fertilizer needs, Crop stress levels
- **Gemini 2.5 Flash**: Advanced LLM for farmer-friendly explanations

### 🌾 Farmi - AI Farming Chatbot
- **Smart Assistant**: Answers farming questions in Hindi-English
- **Context-Aware**: Knows your farm analysis after you run predictions
- **Government Schemes**: PM-KISAN, PMFBY, Kisan Credit Card info
- **Quick Actions**: One-click buttons for common queries

### 🌤️ Weather Integration
- **Real-time Weather**: Current conditions and 4-day forecast
- **Scientific Advice**: Agro-meteorological recommendations
- **Impact Analysis**: How weather affects your specific crop

### 📊 Visual Dashboard
- **Gauge Charts**: Beautiful semi-circle gauges for predictions
- **Collapsible Sections**: Organized information display
- **Responsive Design**: Works on desktop, tablet, and mobile

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Python 3.8+, Flask |
| ML Models | scikit-learn, XGBoost, RandomForest |
| LLM | Google Gemini 2.5 Flash (via google-genai SDK) |
| Frontend | HTML5, CSS3, Vanilla JavaScript |
| Styling | Custom CSS with CSS Variables |

## 📁 Project Structure

```
v5/
├── app.py              # Core ML & LLM classes
├── server.py           # Flask API endpoints
├── models/             # Trained ML models (.pkl files)
│   ├── water_model.pkl
│   ├── fertilizer_model.pkl
│   ├── stress_model.pkl
│   └── preprocessing_pipeline.pkl
├── static/
│   ├── style.css       # All styling (~2000 lines)
│   └── script.js       # All JavaScript (~1000 lines)
├── templates/
│   └── index.html      # Main HTML template
└── training DataSet/   # Training data files
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install flask pandas numpy scikit-learn joblib google-genai
```

### 2. Run the Server
```bash
python server.py
```

### 3. Open in Browser
```
http://127.0.0.1:5000
```

## 🔑 API Keys

The system uses **5 Gemini API keys** with automatic rotation:
- When one key hits rate limit, it automatically switches to the next
- Ensures high availability even during heavy usage

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main web application |
| `/api/predict` | POST | Run ML predictions + LLM analysis |
| `/api/weather` | POST | Get weather data (legacy) |
| `/api/chat` | POST | Send message to Farmi chatbot |
| `/api/chat/actions` | GET | Get quick action buttons |
| `/api/chat/context` | POST | Update Farmi's context |

## 🌱 Input Parameters

| Parameter | Type | Example |
|-----------|------|---------|
| crop_type | String | Wheat, Rice, Cotton |
| growth_stage | String | Germination, Vegetative, Flowering |
| state | String | Punjab, Maharashtra, Tamil Nadu |
| soil_type | String | Loamy, Clay, Sandy |
| irrigation_type | String | Drip, Sprinkler, Flood |
| soil_moisture_pct | Number | 0-100 |
| soil_ph | Number | 4.0-9.0 |
| air_temperature_c | Number | 0-50 |
| humidity_pct | Number | 0-100 |
| rainfall_mm | Number | 0-500 |

## 📊 ML Predictions

| Prediction | Model | Output |
|------------|-------|--------|
| Water Requirement | XGBoost | mm (0-100) |
| Fertilizer Need | RandomForest | kg/ha (0-300) |
| Crop Stress | XGBoost | Low/Medium/High |

## 🤖 Farmi Chatbot Capabilities

- **Before Analysis**: General farming tips, government schemes, crop selection advice
- **After Analysis**: Context-aware responses based on your specific farm data
- **Government Schemes Info**: 
  - PM-KISAN (₹6000/year)
  - PMFBY (Crop Insurance)
  - Kisan Credit Card
  - Soil Health Card
  - eNAM (Online Marketplace)

## 📱 Responsive Design

- **Desktop**: Full layout with all features
- **Tablet (≤768px)**: 2-column grids, stacked sections
- **Mobile (≤480px)**: Single column, full-width cards, optimized chatbot

## 🔧 Configuration

### Change API Keys
Edit `GEMINI_API_KEYS` list in `app.py`:
```python
GEMINI_API_KEYS = [
    "your-api-key-1",
    "your-api-key-2",
    # ... add more keys
]
```

### Change Models
Edit model names in `FarmExplainer.__init__()`:
```python
self.advisor_model = "gemini-2.5-flash"
self.analysis_model = "gemini-2.5-flash-lite"
```

## 📄 License

MIT License - Feel free to use and modify for your projects.

## 👨‍💻 Author

Built with ❤️ for Indian Farmers

---

**🌾 CropFlow** - *Making farming smarter, one prediction at a time.*