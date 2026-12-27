# Airtel Care Retention Intelligence Platform
### IIT Roorkee × Masai School | AI & Data Science Capstone Project

## 1. Project Overview

The Airtel Care Retention Intelligence Platform is an end-to-end data analytics and machine learning solution designed to help a telecom service provider understand customer behaviour, identify potential churn risks, analyze customer support operations, and improve customer retention.

The project combines data engineering, SQL analytics, statistical analysis, machine learning, Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), and an interactive Streamlit dashboard.

### Key Objectives

- Consolidate and clean telecom customer datasets.
- Perform structured database management and SQL analytics.
- Analyze customer support performance and operational trends.
- Develop a machine learning model to predict customer churn.
- Build an AI-powered customer support assistant using RAG.
- Provide actionable insights through an interactive dashboard.

## 2. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | DuckDB, SQL |
| Visualization | Matplotlib, Seaborn, Streamlit |
| Machine Learning | Scikit-learn |
| NLP | Sentence Transformers |
| Deep Learning | PyTorch |
| Language Models | Hugging Face Transformers |
| Retrieval | Semantic Search, Embeddings |
| Testing | Pytest |

## 3. Dataset Overview

The project processes multiple telecom-related datasets.

| Dataset | Records |
|---|---:|
| Subscribers | 2,388 |
| Support Tickets | 3,568 |
| Usage Records | 14,400 |
| Knowledge Base Articles | 16 |
| Plans | 8 |
| Support Agents | 30 |

The datasets contain customer information, subscription details, usage behaviour, support interactions, and knowledge base information.

### Data Processing

The data pipeline includes:

1. Data ingestion.
2. Schema validation.
3. Data cleaning and standardization.
4. Duplicate and missing-value handling.
5. Structured database preparation.
6. Generation of cleaned datasets for analysis.

## 4. Project Architecture

The solution is organized into the following components:

**Part A – Data Engineering**
- Data ingestion.
- Schema definition.
- Data cleaning and preparation.

**Part B – Database and SQL Analytics**
- Database creation.
- Structured data storage.
- SQL-based business analysis.

**Part C – Statistical Analysis**
- Descriptive statistics.
- Customer support performance analysis.
- Hypothesis testing.
- Outlier detection.

**Part D – Machine Learning**
- Feature preparation.
- Model training.
- Model comparison.
- Churn prediction.
- Model evaluation.

**Part E – Knowledge Extraction**
- Knowledge base processing.
- Article and question extraction.
- Structured information preparation.

**Extended Implementation**
- Semantic embedding generation.
- Similarity-based retrieval.
- Retrieval-Augmented Generation.
- Agentic customer support.
- Interactive Streamlit dashboard.

## 5. Statistical Analysis Results

The support-ticket analysis produced the following results:

| Metric | Result |
|---|---:|
| Tickets analyzed | 3,492 |
| Mean resolution time | 26.07 hours |
| Median resolution time | 21.90 hours |
| Standard deviation | 16.71 hours |
| 95th percentile | 58.74 hours |
| Identified outliers | 160 |

Six hypothesis tests were performed to investigate operational patterns and differences in support performance.

These findings help identify potential inefficiencies and opportunities to improve customer service.

## 6. Machine Learning Results

Multiple classification algorithms and configurations were evaluated.

The Random Forest model with balanced class handling was selected as the best-performing model for the project.

### Model Evaluation

| Metric | Result |
|---|---:|
| Accuracy | 84.73% |
| Precision | 42.86% |
| Recall | 31.82% |
| F1-score | 36.52% |
| ROC-AUC | 75.03% |

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 1,910 |
| Testing | 478 |
| Total | 2,388 |

The model provides a foundation for identifying customers who may be at risk of discontinuing their subscriptions.

Accuracy alone is not sufficient for evaluating churn prediction. Recall and precision are also important because incorrectly overlooking a customer at risk can result in lost retention opportunities.

## 7. AI-Powered Customer Support

The project implements a Retrieval-Augmented Generation system using the telecom knowledge base.

### Workflow

1. Customer submits a question.
2. The system processes the query.
3. Semantic embeddings represent the query.
4. Relevant knowledge base articles are retrieved.
5. The retrieved information is used to construct a grounded response.
6. The system provides the answer with its source and confidence information.

### Implementation Components

- Sentence Transformers.
- Vector embeddings.
- Semantic similarity retrieval.
- Knowledge base integration.
- Context-grounded responses.
- Agentic interaction workflow.

The knowledge base contains 16 articles covering billing, plans, roaming, router replacement, SIM replacement, outages, cancellation, and other customer support topics.

## 8. Interactive Dashboard

The Streamlit dashboard provides four primary sections:

1. **Dashboard:** Overall project statistics and visualizations.
2. **Customer Support:** AI-powered customer support interface.
3. **Churn Model:** Model comparison and evaluation.
4. **Data Overview:** Subscriber and support-ticket datasets.

The dashboard provides a unified interface for exploring the analytical and AI components of the project.

## 9. How to Run

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Airtel-Care-Retention
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run Data Processing

```bash
python src/part_a_ingest.py
python src/part_a_clean.py
python src/part_a_schema.py
```

### Step 5: Run Database and Analytics

```bash
python src/part_b_db.py
python src/part_c_stats.py
python src/part_d_model.py
```

### Step 6: Run Knowledge Extraction

```bash
python src/part_e_extract.py
```

### Step 7: Generate Embeddings

```bash
python src/part_f_embeddings.py
```

### Step 8: Test Semantic Retrieval

```bash
python src/part_g_retrieval.py
```

### Step 9: Run the RAG System

```bash
python src/part_h_rag.py
```

### Step 10: Run the Agentic Customer Support System

```bash
python src/part_i_agent.py
```

### Step 11: Launch the Dashboard

```bash
streamlit run app.py
```

Open the local address displayed in the terminal.

**Note:** The scripts should be executed in dependency order. Model training and embedding generation are required before running components that consume their generated artifacts.

## 10. Answers to Assignment Questions

### Part A – Data Engineering

**A-1.** [Insert the verified answer to assignment question A-1.]

**A-2.** [Insert the verified answer to assignment question A-2.]

**A-3.** [Insert the verified answer to assignment question A-3.]

### Part B – Database and SQL

**B-1.** [Insert the verified answer to assignment question B-1.]

**B-2.** [Insert the verified answer to assignment question B-2.]

**B-3.** [Insert the verified answer to assignment question B-3.]

### Part C – Statistical Analysis

**C-1.** The support-ticket dataset contains 3,492 analyzed records. The average resolution time is 26.07 hours, with a median of 21.90 hours.

**C-2.** The standard deviation of resolution time is 16.71 hours, the 95th percentile is 58.74 hours, and 160 outliers were identified.

**C-3.** Six hypothesis tests were performed to investigate differences and patterns in customer support operations.

### Part D – Machine Learning

**D-1.** Multiple classification models were evaluated, and the Random Forest model with balanced class handling was selected.

**D-2.** The selected model achieved 84.73% accuracy and a ROC-AUC of 75.03%.

**D-3.** The model achieved 42.86% precision, 31.82% recall, and a 36.52% F1-score.

**D-4.** The model can support customer retention by identifying potentially high-risk subscribers. Predictions should be used to prioritize retention interventions rather than make automatic cancellation or account decisions.

### Part E – Knowledge Extraction

**E-1.** [Insert the verified answer to assignment question E-1.]

**E-2.** [Insert the verified answer to assignment question E-2.]

**E-3.** [Insert the verified answer to assignment question E-3.]

**E-4.** [Insert the verified answer to assignment question E-4.]

## 11. Trade-off Ledger

| Decision | Trade-off | Rationale |
|---|---|---|
| Python and Pandas | Simplicity versus processing scale | Efficient for the available datasets and analytical workflow. |
| DuckDB | Local database versus managed infrastructure | Enables structured SQL analytics without external database infrastructure. |
| Random Forest | Interpretability versus predictive performance | Provides a practical classification approach for churn prediction. |
| Balanced class handling | Overall accuracy versus minority-class learning | Helps address class imbalance during model training. |
| Sentence Transformers | Embedding quality versus computational cost | Enables semantic retrieval without requiring a large generative model for retrieval. |
| RAG | Grounded answers versus unrestricted generation | Reduces unsupported answers by using retrieved knowledge base information. |
| Streamlit | Development speed versus frontend customization | Enables rapid development of an interactive analytical dashboard. |

## 12. Decision Memo

### Subject: Customer Retention Intelligence and Operational Improvement

### Executive Summary

The Airtel Care Retention Intelligence Platform demonstrates how data analytics, machine learning, and AI-powered support can be integrated into a unified customer retention solution.

The analysis covers 2,388 subscribers, 3,568 support tickets, and 14,400 usage records.

The churn prediction model achieved 84.73% accuracy and a ROC-AUC of 75.03%. However, its recall of 31.82% indicates that further model improvement is necessary before using predictions for large-scale automated retention decisions.

### Key Findings

1. Customer and operational data can be consolidated into a structured analytical environment.
2. Support-ticket analysis provides measurable insights into resolution performance.
3. Machine learning can help prioritize customers for retention interventions.
4. Knowledge-base retrieval can improve the consistency of customer support responses.
5. An integrated dashboard makes analytical findings more accessible.

### Recommendations

- Use churn predictions as a decision-support mechanism.
- Prioritize improving recall while maintaining acceptable precision.
- Investigate the operational causes of long-resolution support tickets.
- Expand the knowledge base as new customer queries arise.
- Monitor model performance and periodically retrain using updated customer data.
- Keep human oversight for important customer retention decisions.

### Final Decision

Proceed with the platform as a decision-support and customer service enhancement solution.

The current implementation establishes a foundation for data-driven customer retention. Before production deployment, the churn model should undergo further validation, monitoring, and improvement.

## 13. Conclusion

The Airtel Care Retention Intelligence Platform integrates data engineering, SQL analytics, statistical analysis, machine learning, semantic retrieval, and generative AI into one solution.

It demonstrates the practical application of AI and Data Science in telecommunications, with a focus on improving customer understanding, operational efficiency, and customer retention.

The project provides a foundation for future improvements in predictive analytics and intelligent customer support.

---

**Project:** Airtel Care Retention Intelligence Platform  
**Program:** IIT Roorkee × Masai School – AI and Data Science  
**Repository Branch:** main
