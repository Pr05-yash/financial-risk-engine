# Enterprise-Grade Credit Risk & Fraud Analytics Engine 🛡️💼

An end-to-end Machine Learning & Software Engineering product designed to detect financial fraud and assess credit risk in real-time. This project leverages *Graph Machine Learning* for relationship tracing, *LightGBM* for high-performance classification, and *SHAP* for regulatory compliance via Explainable AI (XAI).

---

## 🏗️ System Architecture

The system is split into three decoupled layers to mimic production-level FinTech systems:
1. *Data & Graph Pipeline:* Computes financial ratios and extracts multi-hop transaction network metrics (In/Out-Degrees) using NetworkX.
2. *Backend API (FastAPI):* Serves the trained LightGBM model, accepting JSON payloads and returning dynamic risk probability scores.
3. *Analyst Dashboard (Streamlit):* An interactive UI for financial risk managers to input data, view risk alerts, and interpret model decisions instantly.

---

## 🛠️ Tech Stack & Concepts

* *Core ML:* LightGBM, Scikit-Learn
* *Graph Analytics:* NetworkX (Multi-hop Fraud Ring Detection)
* *Explainable AI (XAI):* SHAP (SHapley Additive exPlanations)
* *Backend:* FastAPI, Uvicorn, Pydantic
* *Frontend:* Streamlit
* *Serialization:* Joblib

---

## 📈 Key Features

* *Explainable AI (Regulatory Compliance):* Banking systems cannot operate as a black-box. Integrated SHAP to provide feature-level transparency for automated risk rejections.
* *Network-Graph Feature Engineering:* Traditional models fail when fraudsters route money through multiple intermediate accounts. Using source_out_degree and dest_in_degree metrics catches structured fraud rings.
* *Imbalance Handling:* Handled severe class imbalance (frauds are <1% of the data) utilizing optimized scale_pos_weight hyper-parameters in LightGBM.

---

## 🚀 How to Run the Project Locally

### 1. Clone the Repository & Install Dependencies
```bash
git clone [https://github.com/Pr05-yash/financial-risk-engine.git](https://github.com/Pr05-yash/financial-risk-engine.git)
cd financial-risk-engine
pip install -r requirements.txt