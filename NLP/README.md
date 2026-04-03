# 🛡️ Detect Narrative Manipulation using NLP

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey.svg)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Vercel](https://img.shields.io/badge/Deployed-Vercel-black)](https://vercel.com/)

A machine learning-powered system built with Flask and Python that detects manipulative patterns in text. This application analyzes articles or text to identify:

- 🎭 **General Manipulative Language**
- ⛪ **Religious Manipulation**
- 🏛️ **Political Manipulation**
- ⚖️ **Anti-Constitutional Content**

It not only flags content but also provides **explainable line-level detection**, highlighting exactly which sentences triggered the models and providing confidence scores.

---

## ✨ Features

- **Multi-Category Analysis**: Evaluates text across 4 different manipulation categories using specialized Logistic Regression models.
- **Explainable AI**: Breaks down articles line-by-line to indicate the exact problematic phrases.
- **Rule-Based + ML Hybrid Approach**: Combines robust TF-IDF vectorization/ML with exact keyword matching to catch nuances.
- **Web Interface**: A clean UI (with Intro and Analyzer pages) for submitting text and visualizing flagged excerpts.
- **REST API**: API endpoints available for programmatic access and evaluations.

## 📂 Project Structure

```text
Detect-narrative-manipulation-using-NLP/
├── NLP/
│   ├── app.py               # Main Flask application and API routes
│   ├── detector.py          # Inference pipeline + Explainable logic
│   ├── train_model.py       # ML Model training scripts (Logistic Regression)
│   ├── requirements.txt     # Python dependencies
│   ├── runtime.txt          # Python runtime selection for deployment
│   ├── vercel.json          # Deployment configuration for Vercel
│   ├── templates/           # HTML templates for the Web UI
│   ├── static/              # CSS, JS, and static assets
│   └── models/              # Saved joblib models & metrics artifacts
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- [Git](https://git-scm.com/)

### 1. Clone the Repository
```bash
git clone https://github.com/itsAbhi17/Detect-narrative-manipulation-using-NLP.git
cd Detect-narrative-manipulation-using-NLP/NLP
```
> **Note**: All the application code operates out of the inner `NLP` directory!

### 2. Set Up Virtual Environment
```bash
# Create the environment
python -m venv .venv

# Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate it (Mac/Linux)
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Machine Learning Models
*The project ships with a training script and embedded starter data. You must run this command before starting the server to generate model weights (`.joblib` files) inside the `models/` folder.*
```bash
python train_model.py
```

### 5. Run the Application
```bash
python app.py
```
Open your browser and navigate to [http://127.0.0.1:5000](http://127.0.0.1:5000).

---

## 📡 API Endpoints

You can integrate this tool into other pipelines using its REST API.

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Intro page with Get Started interface |
| `/analyze` | `GET` | Web UI for text analysis |
| `/api/analyze` | `POST` | Core service: Analyzes article text and returns JSON data |
| `/api/metrics` | `GET` | Returns model evaluation metrics (accuracy/F1 scores) |

### Sample Analysis Request

**Request**:
```bash
curl -X POST http://127.0.0.1:5000/api/analyze \
     -H "Content-Type: application/json" \
     -d '{"article": "If you do not act now, everything will collapse. Traitors are among us!"}'
```

**Response Overview**:
- `risk_level`: Low / Medium / High
- `risk_score`: Aggregated threat probability
- `categories`: Contains individual flags, scores, and specific `evidence_lines` for Religious, Political, Anti-Constitutional, and Manipulative categories.

---

## 🏗️ ML Model Details

The system uses a hybrid methodology:
1. **Machine Learning Classifier**: Text segments are processed via a TF-IDF Vectorizer and scored by specific Logistic Regression models for each category.
2. **Deterministic Rulesets**: Specific keywords ("act now", "traitor", "suspend constitution") boost confidence scores or manually trigger flags.

You can modify training datasets and run `python train_model.py` to continuously improve accuracy (metrics logged in `models/metrics.json`).

---

## 🌩️ Deployment

The project is configured for serverless deployment on [Vercel](https://vercel.com/) via the included `vercel.json`.

```bash
# Make sure to install the Vercel CLI
npm i -g vercel

# Login
vercel login

# Deploy to preview and production (inside the NLP/ folder)
vercel
vercel --prod
```

## 📝 Future Improvements

- Replace the embedded toy dataset with a large-scale, formally annotated dataset for production-grade accuracy.
- Build visualizations on the frontend for `risk_score` meters.
- Add additional manipulation classes.
