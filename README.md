# FreshTrack 🍏📊
### Multi-Parameter Machine Learning Platform for Fruit Spoilage Prediction & Quality Intelligence

FreshTrack is an end-to-end, decoupled full-stack intelligence system designed to classify produce freshness condition (**Good** vs. **Bad**) using environmental telemetry (Storage Temperature, Relative Humidity, Light Illuminance, and CO₂ Concentration).

---

## ✨ Key Features

- **Multi-parameter ML quality classification** — Random Forest classifier trained on 13 produce commodities, delivering ~99.95% test accuracy.
- **Real-time environmental predictor** — enter temperature, humidity, light, and CO₂ readings to get an instant Good/Bad quality prediction with confidence score.
- **Photo-based freshness analysis** — upload a produce image for classical computer-vision grading that detects bruising, brown rot, mould, and yellowing/chlorosis.
- **Interactive analytics & commodity comparison dashboards** — all charts computed live from the cleaned CSV via Chart.js; no stale cached data.
- **Cross-device analysis history persisted to MongoDB Atlas** — history is stored in the cloud (`analysis_history` collection), so records are retained across devices and browsers.
- **Exportable PDF quality audit certificates** — generate and download quality audit reports directly from the History page.

---

## 🏛️ Project Architecture

FreshTrack strictly enforces decoupling between the static client layer and the Python API service layer:

```text
FreshTrack/
├── frontend/                       # Static Presentation Layer (Vanilla JS + Bootstrap 5)
│   ├── home.html                   # Modern glassmorphic landing/home page
│   ├── index.html                  # Legacy dashboard entry point
│   ├── pages/
│   │   ├── dashboard.html          # Overview & live metrics dashboard
│   │   ├── predict.html            # Standalone Real-Time Freshness Predictor
│   │   ├── analyzer.html           # Photo-based freshness analyzer
│   │   ├── analytics.html          # Telemetry & Quality Analytics Dashboard
│   │   ├── comparison.html         # Commodity comparison dashboard
│   │   ├── history.html            # Cross-device analysis history (MongoDB-backed)
│   │   ├── reports.html            # Static ML report viewer
│   │   └── single_page_doc.html    # In-app single-page documentation
│   ├── css/
│   │   └── style.css               # Clean modern theme & responsive layout
│   ├── js/
│   │   └── api.js                  # Centralized REST API client (single source of truth for BASE_URL)
│   └── assets/                     # Branding, icons, produce images
│       └── images/
├── backend/                        # High-Performance Python Backend Layer
│   ├── app/
│   │   ├── main.py                 # FastAPI application, CORS middleware, safe error handlers
│   │   ├── core/
│   │   │   └── config.py           # Centralized configuration (.env, CORS, filepaths)
│   │   ├── api/                    # REST API Endpoint Routers
│   │   │   ├── router.py           # Master /api router
│   │   │   ├── health.py           # GET /api/health
│   │   │   ├── analysis.py         # GET /api/analysis/* (summary, fruits, environment, trends, correlation, etc.)
│   │   │   ├── predictions.py      # POST /api/predictions/predict, GET /api/predictions/fruits
│   │   │   ├── history.py          # MongoDB-backed analysis history CRUD
│   │   │   └── vision.py           # POST /api/vision/analyze-image (photo freshness grading)
│   │   ├── schemas/                # Pydantic v2 Request & Response Validation Schemas
│   │   │   ├── health.py
│   │   │   ├── analysis.py
│   │   │   └── prediction.py
│   │   ├── services/               # Reusable Business & ML Logic
│   │   │   ├── data_cleaning.py    # Phase 2 cleaning & validation pipeline
│   │   │   ├── eda.py              # Phase 3 exploratory analytics & Plotly generation
│   │   │   ├── model_training.py   # Phase 4 model training, benchmarking & serialization
│   │   │   ├── model_prediction.py # Phase 4 real-time inference service & guardrails
│   │   │   └── image_analysis.py   # Classical computer-vision freshness grading (HSV + defect detection)
│   │   └── database/
│   │       └── mongodb.py          # MongoDB (Atlas) connection module via PyMongo
│   ├── models/
│   │   ├── freshtrack_model.joblib # Serialized Champion Random Forest Pipeline (99.95% accuracy)
│   │   └── model_metadata.json     # Model training metadata & test metrics
│   ├── data/
│   │   ├── original/
│   │   │   └── Dataset.csv         # Raw ground-truth CSV (12,995 rows) — treated as immutable source of record
│   │   └── processed/
│   │       └── freshtrack_cleaned.csv # Cleaned & normalized CSV (10,738 rows)
│   ├── reports/
│   │   ├── data_cleaning_report.md # Phase 2 cleaning report
│   │   ├── eda_report.md           # Phase 3 exploratory data analysis report
│   │   ├── model_evaluation.md     # Phase 4 machine learning evaluation report
│   │   ├── charts/                 # Phase 3 Interactive Plotly HTML Visualizations (5 charts)
│   │   └── ml_charts/              # Phase 4 ML Diagnostic Visualizations (4 charts)
│   ├── tests/
│   │   └── test_full_system.py     # 19-point end-to-end integration test suite
│   ├── requirements.txt            # Python dependencies (FastAPI, scikit-learn, pandas, etc.)
│   ├── .env.example                # Environment variable configuration template
│   └── .env                        # Active local environment configuration
├── run_backend.bat                 # One-click Windows launcher for FastAPI Uvicorn server
├── run_frontend.bat                # One-click Windows launcher for static HTTP frontend
├── README.md                       # Comprehensive system documentation
└── .gitignore                      # Standard ignores
```

---

## 🛠️ Technology Stack

| Layer | Component | Implementation |
| :--- | :--- | :--- |
| **Frontend** | UI & Components | HTML5, CSS3, Bootstrap 5.3, Bootstrap Icons |
| **Data Viz** | Interactive UI Charts | **Chart.js** (loaded via CDN — powers dashboard, analytics, and comparison pages) |
| **Data Viz** | Backend Report Charts | **Plotly.js** (server-side generation of static report HTML charts in `backend/reports/`) |
| **API Client** | REST Communication | Vanilla JavaScript (`fetch` wrapper in [frontend/js/api.js](file:///d:/collegeprojects/fresh_track/frontend/js/api.js)) |
| **Backend API** | REST Framework | Python **FastAPI** + **Uvicorn** (Asynchronous ASGI) |
| **Data Validation** | Schema & Guardrails | **Pydantic v2** |
| **Data Processing** | Analytics & EDA | **Pandas >=2.2**, **NumPy >=1.26** |
| **Machine Learning** | Classifier Engine | **Scikit-learn >=1.4** (Random Forest, Decision Tree, Logistic Regression) |
| **Model Storage** | Serialization | **Joblib >=1.3** (Compressed end-to-end pipeline) |
| **Image Processing** | Photo Freshness Analysis | **Pillow >=10.0** (HSV color analysis, defect & yellowing detection) |
| **Database** | Persistence | **MongoDB (Atlas)** + **PyMongo** |

---

## 🔒 Strict Architecture & Security Rules

1. **Complete Isolation:** `frontend/` contains only static client assets (HTML/CSS/JS). No Python code exists in the frontend, and no frontend code resides in `backend/app/`.
2. **REST-Only Communication:** All data flows through standard HTTP REST endpoints (`/api/*`).
3. **Single API Configuration Point:** All routing originates from `API_CONFIG.BASE_URL` in [frontend/js/api.js](file:///d:/collegeprojects/fresh_track/frontend/js/api.js).
4. **Data Immutability:** The raw dataset [backend/data/original/Dataset.csv](file:///d:/collegeprojects/fresh_track/backend/data/original/Dataset.csv) is treated as the immutable ground-truth source of record and is never modified by the application pipeline.
5. **Zero Secrets in Frontend:** All environment variables reside strictly in `backend/.env`.
6. **No Node.js / React Runtime:** The frontend is 100% lightweight Vanilla JavaScript with zero npm dependencies.

---

## 🚀 How to Run Frontend and Backend Separately

### Option 1: One-Click Windows Launchers (Recommended)

1. **Launch the Backend API Server:**
   - Double-click `run_backend.bat` (or run in terminal: `.\run_backend.bat`).
   - Starts FastAPI on [http://127.0.0.1:8000](http://127.0.0.1:8000).
   - Interactive Swagger API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
2. **Launch the Frontend Client:**
   - Double-click `run_frontend.bat` (or run in terminal: `.\run_frontend.bat`).
   - Serves the frontend on [http://127.0.0.1:5500](http://127.0.0.1:5500).
   - Open browser at [http://127.0.0.1:5500/home.html](http://127.0.0.1:5500/home.html).

---

### Option 2: Manual Terminal Commands

#### Terminal 1: Backend
```powershell
cd d:\collegeprojects\fresh_track\backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

#### Terminal 2: Frontend
```powershell
cd d:\collegeprojects\fresh_track\frontend
python -m http.server 5500
```
Open browser at: [http://127.0.0.1:5500/home.html](http://127.0.0.1:5500/home.html).

---

## 📡 REST API Reference

| Method | Endpoint | Description | Sample Response / Status |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Health check & model readiness | `{"status": "healthy", "model_availability": true}` |
| `GET` | `/api/analysis/summary` | Cleaned dataset summary metrics | `{"total_records": 10738, "good_quality_percentage": 52.64}` |
| `GET` | `/api/analysis/fruits` | Fruit-wise quality cross-tabulations (13 commodities) | `{"fruits": {"Tomato": {...}, "Banana": {...}, ...}}` |
| `GET` | `/api/analysis/environment` | Mean/median/std environmental statistics by quality & fruit | `{"overall_by_quality": {"Good": {...}, "Bad": {...}}}` |
| `GET` | `/api/analysis/quality-trends` | Per-sensor binned Good%/Bad% trend data for line charts | `{"success": true, "sensors": {"temperature_c": {"label": "Temperature", "unit": "°C", "bins": [{"label": "-1.0–2.9", "mid": 1.0, "count": 900, "good_percentage": 99.8, "bad_percentage": 0.2}]}}}` |
| `GET` | `/api/analysis/correlation` | 5×5 Pearson correlation matrix (sensors + quality) and normalized sensor predictive weights | `{"success": true, "labels": [...], "matrix": [[...]], "sensor_weights": [{"label": "Light", "weight": 44.9}, ...]}` |
| `GET` | `/api/analysis/scatter-data` | Sample observations + Pandas describe() statistics + correlations | `{"samples": [...], "describe": {...}}` |
| `GET` | `/api/analysis/typical-readings` | Representative mean readings for a fruit/quality combination (used by photo analysis) | `{"temperature_c": 24.1, "humidity_percent": 82.3, ...}` |
| `GET` | `/api/analysis/dataset/download` | Streams the cleaned CSV file | `Content-Type: text/csv` |
| `GET` | `/api/predictions/fruits` | Supported fruit commodities (13 total) | `{"supported_fruits": ["Tomato", "Banana", "Orange", "Apple", "Grapes", "Mango", "Papaya", "Strawberry", "Carrot", "Potato", "Spinach", "Broccoli", "Cucumber"]}` |
| `POST` | `/api/predictions/predict` | Real-time ML freshness inference | `{"predicted_quality": "Good", "confidence": 0.998}` |
| `POST` | `/api/vision/analyze-image` | Image/photo-based freshness analysis — classical CV (HSV color + defect/yellowing detection) | `{"success": true, "predicted_quality": "Bad", "freshness_score": 7.0, "confidence": 93.3, "diagnosis": "Spoilage indicators detected: Brown discoloration present (26%); Yellowing/chlorosis detected (27%)"}` |
| `POST` | `/api/history` | Save an analysis record to MongoDB Atlas | `{"success": true, "id": "PHOTO-1699999999999"}` |
| `GET` | `/api/history` | List analysis history records (filterable by fruit) | `{"success": true, "count": 12, "records": [...], "storage": "mongodb"}` |
| `DELETE` | `/api/history/{record_id}` | Delete a history record by ID | `{"success": true, "deleted": 1}` |
| `GET` | `/api/history-status` | MongoDB connectivity check | `{"mongodb_available": true}` |

---

## 🧪 Comprehensive Integration Test Suite

To run the complete 19-point system audit covering dataset integrity, EDA services, ML model inference, input validation, and API contracts:

```powershell
python backend/tests/test_full_system.py
```

Expected output:
```text
=================================================================
FRESH TRACK PHASE 7: COMPLETE SYSTEM INTEGRATION AUDIT
=================================================================
[PASS] 1. Original Dataset Immutability
[PASS] 2. Cleaned Dataset Validation
[PASS] 3. Phase 3 EDA Metric Computations
[PASS] 4. Phase 3 Interactive Plotly Charts Verification
[PASS] 5. Serialized Random Forest Model File Verification
[PASS] 6. ML Prediction: Optimal Fresh Tomato
[PASS] 7. ML Prediction: High-Light Degraded Tomato
[PASS] 8. Phase 4 ML Diagnostic Visualizations Verification
[PASS] 9. Input Guardrail: Unsupported Fruit Rejection
[PASS] 10. Input Guardrail: Negative Humidity Rejection
[PASS] 11. REST API: GET /api/health Handler
[PASS] 12. REST API: GET /api/analysis/summary Handler
[PASS] 13. REST API: GET /api/analysis/fruits Handler
[PASS] 14. REST API: GET /api/analysis/environment Handler
[PASS] 15. REST API: GET /api/predictions/fruits Handler
[PASS] 16. REST API: POST /api/predictions/predict Handler
[PASS] 17. Frontend Interface & Client Files Verification
[PASS] 18. Architecture Boundary: Zero Python Code in Frontend
[PASS] 19. Architecture Boundary: Zero HTML/JS Code in Backend app/
-----------------------------------------------------------------
AUDIT SUMMARY: 19 PASSED, 0 FAILED (100% Success)
=================================================================
```

---

## ⚠️ Important Dataset & Model Limitations

> [!IMPORTANT]
> - **Snapshot Sensor Telemetry:** The dataset and model evaluate snapshot environmental storage conditions (`temperature_c`, `humidity_percent`, `light_lux`, `co2_ppm`) paired with a categorical quality label (`Good` vs. `Bad`).
> - **No Temporal Duration in Data:** The dataset contains zero timestamps, storage durations, or elapsed shelf-life days. The model **does not estimate remaining days until expiry** or predict future decay rates.
> - **Statistical Confidence:** Model confidence reflects mathematical likelihood within calibrated chamber ranges (21°C–27°C, 71%–95% RH) and does not represent an absolute biological guarantee against unmonitored microbial contamination or physical bruising.
