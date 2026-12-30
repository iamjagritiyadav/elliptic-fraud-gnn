<div align="center">

# Elliptic Sentinel

### Graph Neural Network-Based Cryptocurrency Fraud Detection

*Exploring illicit transaction patterns through graph learning, temporal evaluation and intelligent risk prioritization.*

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-3C2179?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-EC6B23?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

![Domain](https://img.shields.io/badge/Domain-Blockchain%20%26%20Graph%20ML-green)
![Transactions](https://img.shields.io/badge/Transactions-203%2C769-blue)
![Models](https://img.shields.io/badge/ML%20Models-3-blue)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-success)

[**Live Application**](https://blockchain-fraud-detection.streamlit.app/)

</div>

---

## 1. Overview

Elliptic Sentinel is a graph-based machine learning research platform designed to identify potentially illicit Bitcoin transactions using the Elliptic transaction dataset.

The system compares a tabular **XGBoost** baseline with two graph neural network architectures: a **Graph Convolutional Network (GCN)** and **Directed GraphSAGE**. Rather than treating transactions solely as independent records, the graph models learn from their payment-flow relationships.

The platform explores applications in blockchain risk analysis, fraud detection and capacity-constrained transaction investigation through an interactive research dashboard.

**Keywords:** Graph Neural Networks, GraphSAGE, Blockchain Analytics, Fraud Detection, Temporal Machine Learning.

---

## 2. Core Capabilities

| Module | Functionality |
|---|---|
| Transaction Graph | Directed payment-flow graph with 203,769 transaction nodes |
| Fraud Classification | XGBoost, GCN and Directed GraphSAGE models |
| Temporal Evaluation | Chronological training, validation and exploratory testing |
| Class Imbalance Handling | Weighted training and exclusion of unknown labels from supervised targets |
| Risk Prioritization | Fixed top-1% alert selection across all transactions in the evaluation period |
| Transaction Prediction | Retrospective GraphSAGE prediction for an existing Elliptic transaction ID |
| Model Analytics | Performance comparisons, precision, recall, F1 and ranking metrics |
| Research Dashboard | Dataset overview, model results, prediction and methodology |

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Elliptic Transaction Dataset"] --> B["Data Preprocessing"]
    B --> C["Temporal Data Split"]
    C --> D["Tabular Features"]
    C --> E["Transaction Graph"]
    D --> F["XGBoost"]
    E --> G["GCN — Undirected"]
    E --> H["Directed GraphSAGE"]
    F --> I["Transaction Risk Scores"]
    G --> I
    H --> I
    I --> J["Validation Threshold Selection"]
    J --> K["Exploratory Evaluation"]
    I --> K
    I --> L["Top-1% Alert Ranking"]
    K --> M["Research Dashboard"]
    L --> M

    style A fill:#F1F5F9,stroke:#64748B,color:#334155
    style B fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    style C fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    style D fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    style E fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    style F fill:#EDE9FE,stroke:#8B5CF6,color:#4C1D95
    style G fill:#EDE9FE,stroke:#8B5CF6,color:#4C1D95
    style H fill:#EDE9FE,stroke:#8B5CF6,color:#4C1D95
    style I fill:#FEF3C7,stroke:#D97706,color:#78350F
    style J fill:#FEF3C7,stroke:#D97706,color:#78350F
    style K fill:#DCFCE7,stroke:#16A34A,color:#14532D
    style L fill:#DCFCE7,stroke:#16A34A,color:#14532D
    style M fill:#D1FAE5,stroke:#059669,color:#064E3B
```

---

## 4. Dataset and Model Development

The project uses the **Elliptic Bitcoin transaction dataset**, where nodes represent transactions, edges represent directed payment flows and labels indicate licit, illicit or unknown status.

| Dataset Metric | Value |
|---|---:|
| Transaction Nodes | 203,769 |
| Directed Edges | 234,355 |
| Input Features | 165 |
| Local Features | 93 |
| Aggregated Features | 72 |
| Time Steps | 49 |

### Temporal Data Split

| Partition | Time Steps | Transactions | Labelled | Illicit | Licit | Unknown |
|---|---:|---:|---:|---:|---:|---:|
| Training | 1–29 | 120,804 | 26,381 | 2,871 | 23,510 | 94,423 |
| Validation | 30–34 | 15,461 | 3,513 | 591 | 2,922 | 11,948 |
| Exploratory Test | 35–49 | 67,504 | 16,670 | 1,083 | 15,587 | 50,834 |

Feature scaling is fitted on training rows only. Unknown labels remain available as graph context but are excluded from supervised targets and labelled metrics.

### Model Architectures

| Model | Architecture |
|---|---|
| XGBoost | Gradient-boosted tabular classification baseline |
| GCN | Two graph convolutional layers, 64 hidden channels, undirected graph |
| Directed GraphSAGE | Two message-passing layers, 64 hidden channels, separate incoming/outgoing aggregation and degree features |

The graph models use weighted binary cross-entropy, Adam optimization, early stopping and five random seeds (42–46). Average precision is the primary validation selection metric.

---

## 5. Model Performance

### Exploratory Test Evaluation

| Model | Average Precision | ROC-AUC | F1 (Validation-Selected Threshold) |
|---|---:|---:|---:|
| XGBoost | **0.5209** | **0.8849** | **0.6732** |
| GCN | 0.4823 ± 0.0476 | 0.8628 ± 0.0144 | 0.4993 ± 0.0452 |
| Directed GraphSAGE | 0.3751 ± 0.0413 | 0.8740 ± 0.0048 | 0.4975 ± 0.0219 |

### Fixed-Capacity Evaluation — Top 1%

| Model | Labelled-Alert Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| XGBoost | 0.0000 | 0.0000 | 0.0000 | 0.9325 |
| GCN | 0.7882 ± 0.0606 | 0.1256 ± 0.0136 | 0.2166 ± 0.0226 | 0.9410 ± 0.0014 |
| Directed GraphSAGE | 0.4336 ± 0.0931 | 0.0325 ± 0.0067 | 0.0603 ± 0.0121 | 0.9343 ± 0.0011 |

The alert-ranking workflow selects **676 of 67,504 transactions** without consulting labels. Score ties are resolved using ascending string-form transaction IDs. Labelled-alert precision excludes unknown-label alerts; recall and accuracy use the known-label test population.

- **XGBoost** achieves the strongest reported AP and ROC-AUC.
- **GCN** achieves the strongest reported mean precision, recall and F1 under the fixed 1% alert budget.
- **Directed GraphSAGE** explores the contribution of directed transaction relationships and degree features.

*GCN and GraphSAGE results are mean ± standard deviation across five seeds. XGBoost is a single validation-selected baseline using its first-tree score. F1 thresholds are selected on labelled validation data and frozen before test evaluation. The test period was examined during development; these results are exploratory, not independent final-holdout performance.*

---

## 6. Technology Stack

<div align="center">

<img src="https://skillicons.dev/icons?i=python,pytorch,sklearn,github&perline=4" alt="Technology Stack"/>

</div>

| Technology | Application |
|---|---|
| Python | Data engineering and application logic |
| PyTorch / PyTorch Geometric | Graph construction, GCN and GraphSAGE |
| XGBoost | Tabular fraud classification |
| Pandas / NumPy | Dataset preprocessing and feature engineering |
| Scikit-learn | Feature scaling and model evaluation |
| Streamlit | Interactive research dashboard |
| Pytest | Automated software testing |

---

## 7. Application Interface

The dashboard brings research results and retrospective transaction analysis into a single workspace:

1. **Overview** — dataset statistics, temporal splits and model architecture.
2. **Model Performance** — ranking metrics, threshold-based classification and fixed-capacity evaluation.
3. **Transaction Prediction** — enter an existing Elliptic transaction ID to obtain a model score, predicted class and available dataset label using the saved seed-42 Directed GraphSAGE checkpoint.
4. **Methodology & Limitations** — evaluation protocol, calibration and research scope.

The application uses saved evaluation artifacts and the existing dataset. It does not score new or live blockchain transactions.

---

## 8. Deployment and Local Setup

| Component | Implementation |
|---|---|
| Web Application | Streamlit |
| Inference | Saved Directed GraphSAGE checkpoint, CPU |
| Python Version | 3.11 |
| Software Tests | 103 passed (previous documented run) |

```bash
git clone https://github.com/iamjagritiyadav/elliptic-fraud-gnn.git
cd elliptic-fraud-gnn
python -m pip install -e ".[dev]"
streamlit run app/main.py
```

The prediction interface requires the saved checkpoint, processed transaction graph and scaled feature artifacts. Keep the repository's artifact paths intact.

Run the test suite with:

```bash
python -m pytest -v
```

---

## 9. Research Scope

This project is a retrospective research prototype. The original test period was inspected during development, period-level graph views can include later transactions within the same period, and the source dataset's aggregated features may contain temporal information leakage. Unknown labels limit the interpretation of reported metrics.

Future research includes an untouched evaluation period, feature-provenance auditing, temporal robustness, explainability and drift monitoring. Verify the original dataset's licensing terms before redistribution.

Predictions should not be used as the sole basis for financial, compliance or enforcement decisions.

---

<div align="center">

### Elliptic Sentinel

*Advancing blockchain risk research through graph intelligence and reproducible machine learning.*

</div>
