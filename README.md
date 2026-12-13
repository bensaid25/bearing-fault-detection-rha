# Intelligent Bearing Fault Detection and Remaining Health Assessment

A multi-agent predictive maintenance system for industrial machines. Specialised agents handle data ingestion, signal processing, anomaly detection, fault classification, remaining useful life (RUL) prediction and maintenance advice. A supervisor agent coordinates them, checks that each model is applied only to compatible data, and sends the results to a FastAPI + Streamlit dashboard.

## 🎯 Objective

Detect bearing faults, estimate a motor's Remaining Useful Life (RUL), and detect vibration anomalies in real time, using sensor data from an ESP32-based IoT setup, and explain the results in maintenance terms.

## 🏗️ Architecture

### Data pipeline

```
Machine/Motor → Sensors (MPU6050) → ESP32 → Wi-Fi/MQTT → Backend (FastAPI) → Multi-agent system → Dashboard (Streamlit)
```

![Architecture](docs/overall.png)

### Multi-agent system

```mermaid
graph TD;
    sup["Supervisor / Orchestrator Agent<br/>understands the request, checks data compatibility,<br/>chooses agents, coordinates results"];
    sup --> ing["1. Data Ingestion Agent<br/>receives and validates sensor data"];
    sup --> sig["2. Signal Processing Agent<br/>prepares windows, extracts features"];
    sup --> ano["3. Anomaly Detection Agent<br/>detects abnormal motor behavior"];
    sup --> cls["4. Fault Classification Agent<br/>identifies fault categories<br/>when compatible data are available"];
    sup --> rul["5. RUL Prediction Agent<br/>estimates remaining useful life<br/>when a compatible model exists"];
    sup --> adv["6. Maintenance Advisor Agent<br/>combines verified results into<br/>explanations and recommendations"];
    adv --> dash["FastAPI + Streamlit dashboard<br/>results, machine status, alerts, explanations"];
```

Each functionality is carried by one agent; the supervisor decides which agents run for a given request.

- **Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph) with deterministic, rules-based routing and an optional LLM fallback (local model via Ollama). The system does not depend on the LLM for routing.
- **Compatibility check:** before a model is used, the supervisor checks that the incoming data fit what that model expects. Fault classification and RUL prediction run only when compatible data or a compatible model exist; otherwise the system says so instead of producing a number.
- **Verified results only:** the Maintenance Advisor builds its explanations from the structured outputs of the other agents, so the explanation cannot invent or misread numbers.

## 🧠 AI Components

| Component | Dataset | Task | Final model | Reported result |
|---|---|---|---|---|
| 1 — Fault classification | CWRU (Case Western Reserve University) | Normal / Ball fault / Inner-race / Outer-race | XGBoost | 0.71 macro-F1, 0.97 ROC-AUC |
| 2 — RUL prediction | NASA C-MAPSS (FD001) | Remaining Useful Life | LSTM | 13.35-cycle RMSE |
| 3 — Anomaly detection | NASA IMS | Unsupervised anomaly detection (vibration signals) | Isolation Forest (trained on healthy data only) | Flagged sustained degradation 4.7 days before the end of the run |

The evaluation protocols are in `final-notebooks/`. These results were obtained on the public benchmark datasets above.

## 🔬 Real motor data

Real vibration data were acquired from our own motor (ESP32 + MPU6050) and transmitted to the FastAPI backend, so the ingestion path is validated on physical hardware.

**The three models have not yet been evaluated on these real measurements.** The benchmark datasets and the real setup differ in sampling rate, sensor configuration and input features, so applying the models directly would give results that cannot be trusted. This is why the supervisor checks compatibility before routing data to a model.

Planned next steps:

- Record a healthy baseline on the real motor and calibrate the anomaly detector on it (no fault labels needed).
- Evaluate fault classification and RUL on real data only once matching labelled or run-to-failure data are available.

## 🤖 Orchestration details (LangGraph)

The LLM fallback is called only when the deterministic rules cannot map the request to an agent. Its answer is accepted only if it names a valid agent; otherwise the request is rejected with an explicit error.

The orchestration layer routes an incoming request to the right agents using deterministic key-based rules (`agents/rules.py`). A local LLM (Ollama, tool calling) is an optional fallback; it receives a structural summary of the payload (key names, types and lengths, never the raw sensor values). Small models report meaningless confidence values, so the model's own confidence is never used.

### Run it

Install [Ollama](https://ollama.com/download) (only needed for the optional LLM fallback), then:

```bash
ollama pull llama3.2:3b
python tools/test_graph.py
```

The default model is `llama3.2:3b`. To use another one, set `AGENT_LLM_MODEL` (PowerShell: `$env:AGENT_LLM_MODEL = "llama3.1:8b"`).

### Routing evaluation (earlier LLM-first router)

The numbers below were measured on the earlier design, where the LLM proposed a pipeline and the rules validated it. `python tools/eval_routing.py --runs 20 --attempts N` uses synthetic payloads with the real structure and measures routing only (no prediction is run). Raw reports are in `docs/`.

| Model | Attempts per call | Calls | Valid answers | Wrong routes |
|---|---|---|---|---|
| llama3.2:3b | 1 | 60 | 51 (85%) | 0 |
| llama3.2:3b | up to 3 | 60 | 60 (100%) | 0 |
| llama3.1:8b | up to 3 | 30 | 26 (87%) | 0 |

With a single attempt, all 9 failures of the 3B model had the same cause: it wrote the tool call as JSON text instead of invoking it. Retrying removed them in a 60-call run. The 8B model's 4 failures were not classification errors: the local Ollama server process crashed (exit status 0xc0000409). It also took roughly 4 to 6 times longer per call on CPU (5 to 10 s against 1 to 1.5 s), so the 3B model is the default.

No model chose the wrong pipeline. Zero failures in 60 calls does not mean the failure rate is zero, which is one reason the system now routes with deterministic rules first. The payloads are synthetic and easy to tell apart, and the 8B sample is small, so this measures routing only and is not a verdict on the 8B model.

### Limitations

- A payload whose shape the rules do not recognise raises `ValueError`.
- The models are trained on public benchmark data and have not been validated on the real motor measurements (see [Real motor data](#-real-motor-data)).
- C-MAPSS is simulated turbofan data, so the RUL model is not expected to transfer to a motor bearing.
- IMS anomaly results on the `2nd_test` run have not yet been cross-checked against the original notebook's own scoring.

## 📁 Project structure

```
├── final-notebooks/         # Final training/analysis notebooks for the 3 components
│   ├── cwru/
│   ├── cmapss/
│   │   ├── ML/
│   │   ├── DL/
│   │   └── model_comparison.ipynb
│   └── ims/
├── models/
│   └── production/          # Final trained models used by the API
├── src/                     # Core source code
├── api/                     # FastAPI backend
│   ├── app.py
│   ├── model_loader.py
│   ├── inference_cwru.py
│   ├── inference_cmapss.py
│   ├── inference_ims.py
│   ├── inference_sensor.py
│   └── schemas.py
├── agents/
│   ├── supervisor.py            # orchestrator: checks compatibility, picks agents
│   ├── ingestion_agent.py       # receives and validates sensor data
│   ├── signal_agent.py          # windowing + feature extraction
│   ├── anomaly_agent.py         # Isolation Forest anomaly detection
│   ├── classification_agent.py  # CWRU fault classification
│   ├── rul_agent.py             # RUL prediction
│   ├── advisor_agent.py         # explanations + recommendations
│   ├── rules.py                 # deterministic routing rules
│   ├── graph.py                 # LangGraph graph
│   └── llm_client.py            # optional Ollama fallback
├── frontend/                # Streamlit dashboard
├── IoT equipments/          # ESP32 firmware, MPU6050 wiring, MQTT publishing
├── integration_material/    # Real hardware setup (components, wiring docs, photos)
├── vibration_test/          # Real vibration test setup and recorded results
├── tests/                   # Automated tests (pytest)
├── tools/                   # Utility scripts (payloads, model inspection, agent runs)
│   ├── generate_test_payloads.py
│   ├── generate_real_test_payloads.py
│   ├── inspect_models.py
│   ├── test_api.py
│   ├── test_graph.py        # LangGraph pipeline on real models
│   ├── eval_routing.py      # routing evaluation
│   └── sample_payloads/
├── docs/                    # Figures and routing evaluation reports
├── pytest.ini
└── requirements.txt
```

## ⚙️ Installation

```bash
git clone https://github.com/bensaid25/bearing-fault-detection-rha.git
cd bearing-fault-detection-rha
python -m venv venv
source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

The optional LLM fallback also needs the [Ollama](https://ollama.com/download) application and a pulled model (see [Orchestration details](#-orchestration-details-langgraph)). The rest of the project does not.

## 🚀 Usage

**1. Run the API (FastAPI)**
```bash
uvicorn api.app:app --reload
```

**2. Run the IoT sensor stream**
```bash
# See IoT equipments/README.md for ESP32 flashing and MQTT setup
```

**3. Run the dashboard (Streamlit)**
```bash
cd frontend
streamlit run app.py
```

## ✅ Tests

37 automated tests:

- **25 API tests** (`test_cwru.py`, `test_cmapss.py`, `test_ims.py`, `test_sensor.py`, `test_health.py`) covering the prediction endpoints. They load the models in `models/production/`.
- **12 agent tests** (`test_agent_rules.py`, `test_agent_graph.py`, `test_agent_classifier.py`) covering the routing rules, the graph and the classifier retries. The LLM is mocked, so they need neither Ollama nor the model files.

```bash
pytest tests/
pytest tests/test_agent_rules.py tests/test_agent_graph.py tests/test_agent_classifier.py   # agent layer only
```

Utility scripts in `tools/` generate test payloads (`generate_test_payloads.py`, `generate_real_test_payloads.py`) and inspect loaded models (`inspect_models.py`).

## 📦 Models

The final trained models are included in the repository under `models/production/`, so the pipeline runs after cloning.

Verify that the models load correctly with:
```bash
python tools/inspect_models.py
```

## 🔧 Hardware setup

- `IoT equipments/` — ESP32 + MPU6050 firmware and wiring
- `integration_material/` — full real-world hardware integration (components used, wiring diagrams, setup photos)
- `vibration_test/` — real vibration test bench setup and recorded results (acquired and sent to FastAPI; model evaluation on these data is still pending)

## 📊 Demo

![Dashboard](docs/dashboard.png)

## 📜 License

This project is licensed under the MIT License.
