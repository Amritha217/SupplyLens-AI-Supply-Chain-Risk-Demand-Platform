# 🚢 SupplyLens AI

**Predictive Supply Chain Risk & Delivery Intelligence Platform**

SupplyLens AI predicts late-delivery risk, forecasts weekly product demand and provides an AI assistant to review risky orders.

---

## 🎯 Capabilities

| Capability | What it does |
| --- | --- |
| Delay risk | Predicts whether an order is at risk of late delivery |
| Demand forecast | Estimates next week's units for a product |
| Review workflow | Flags risky orders, applies rule-based actions and waits for human approval |
| Assistant | Answers questions by calling the prediction and data tools |

---

## 📊 Dataset

**DataCo Supply Chain Dataset**: 180,519 rows and 53 columns. The delay target is `Late_delivery_risk`.

---

## ⏱️ Late-Delivery Risk Model

### Leakage prevention
Post-order fields such as `Delivery Status`, `Days for shipping (real)`, `shipping date (DateOrders)` and `Order Status` are removed, along with identifiers, personal and redundant columns.

### Validation
Data is split by order timestamp: about 80% for training and the most recent 20% for testing. A later slice of the training period is used for validation, and `TimeSeriesSplit` is used for hyperparameter search.

### Features
29 inputs: 14 categorical (one-hot encoded) and 15 numerical or date-derived (standardized).

### Models
Logistic Regression, Random Forest, XGBoost and LightGBM were compared. A Random Forest was selected. The differences between tree models were small.

### Threshold
The threshold is chosen on validation data: the highest recall with precision of at least 0.75. Current value: **TBD**

### Test performance

| Metric | Result |
| --- | ---: |
| Accuracy | TBD |
| Precision | TBD |
| Recall | TBD |
| F1 | TBD |
| ROC-AUC | TBD |

---

## 📦 Demand Forecasting

Weekly demand for 118 products, evaluated one week ahead on products with recent sales. The 4-week moving average was selected on validation data.

| Method | Validation WAPE | Test WAPE |
| --- | ---: | ---: |
| Naive | 18.58% | 39.25% |
| 4-week moving average | **16.03%** | 49.63% |
| 8-week moving average | 16.91% | 57.43% |

---

## 🤖 Agentic AI Layer

Built with LangGraph and LangChain, using `openai/gpt-oss-20b` on Groq.

```text
Review workflow:
Find risky orders → Add demand → Apply rules and summarize → Human approval

Assistant:
Question → LLM picks tools → delay_risk / demand_forecast / order_facts → Answer
```

The demo uses a fixed "today" (`AS_OF` in `src/tools.py`) because the data is historical.

---

## 📁 Project Structure

```text
supplylens-ai/
├── app/main.py            # FastAPI
├── src/
│   ├── tools.py           # Prediction and forecast functions
│   ├── agent.py           # Review workflow
│   ├── chat.py            # Tool-calling assistant
│   ├── app.py             # Assistant screen
│   └── evaluate.py        # Agent checks
├── frontend.py            # Prediction screen
├── notebooks/
├── data/                  # Not in Git
├── models/                # Not in Git
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🚀 Running Locally

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd supplylens-ai
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

1. Put `DataCoSupplyChainDataset.csv` in `data/raw/`.
2. Run both notebooks to create the model and forecast files.
3. Create `.env` with `GROQ_API_KEY=your_key`.
4. Start the services, each in its own terminal:

```bash
uvicorn app.main:app --reload
python -m streamlit run frontend.py
python -m streamlit run src/app.py --server.port 8502
```

API documentation: `http://127.0.0.1:8000/docs`

---

## 🐳 Docker

Create the data and model files first, then:

```bash
docker build -t supplylens-ai .
docker run --env-file .env -p 8000:8000 -p 8501:8501 -p 8502:8502 supplylens-ai
```

---

## 🔌 API

- `GET /` is the health check.
- `POST /predict` returns `risk_probability`, `risk_prediction`, `risk_label` and `threshold`.

---

## ⚠️ Limitations

- Historical data only, with no live integration.
- No stock data, so no reorder recommendations.
- Risk scores are not checked for calibration.
- The risk model appears to depend heavily on shipping mode.
- Demand forecast error is much higher on the test period.
- Agent testing is limited to a small set of questions.

---

## 🛣️ Future Work

SHAP explanations, probability calibration, a larger agent evaluation set, automated tests and cloud deployment.