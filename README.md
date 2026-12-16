      # 🔬 Research Intelligence RAG

### AI-Powered Research Assistant | LightRAG | OpenAI | RAGAS | Streamlit

An interactive AI research assistant that helps users explore research papers, retrieve relevant information, and generate context-grounded answers using Retrieval-Augmented Generation (RAG).

Built with **LightRAG** for knowledge representation and retrieval, **OpenAI** for language generation, and **RAGAS** for systematic evaluation.

<p align="center">
  <a href="https://research-intelligence-rag-f3zx5rxv8f3qgub425ahek.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Try_Live_Demo-Streamlit-FF4B4B?style=for-the-badge" alt="Live Demo"/>
  </a>
  <a href="https://github.com/Syed-SS/research-intelligence-rag">
    <img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub"/>
  </a>
</p>

---

## 🚀 Live Application

**[Open Research Intelligence RAG](https://research-intelligence-rag-f3zx5rxv8f3qgub425ahek.streamlit.app/)**

The application provides two ways to explore the research knowledge base.

### 1. Free Demo — Explore Without an API Key

- Explore 10 curated research insights.
- Browse 5 research topics.
- Select predefined research questions.
- View pre-generated answers.
- Explore source-paper references.
- Copy answers instantly.

### 2. Live RAG — Ask Your Own Questions

- Connect using your own OpenAI API key.
- Submit custom research questions.
- Retrieve information from the indexed research knowledge base.
- Generate responses using retrieved research context.
- Explore relevant research sources.

The two experiences are available within one Streamlit application.

---

## 💡 What Does This Project Solve?

Research papers contain valuable information, but finding specific evidence across multiple documents can be time-consuming.

This application demonstrates how an AI-powered knowledge assistant can:

- Make research collections easier to explore.
- Retrieve relevant information from multiple papers.
- Generate context-grounded responses.
- Support research discovery and technical investigation.
- Provide a structured approach to evaluating RAG quality.

### Potential Applications

- Research and academic knowledge assistants.
- Technical documentation Q&A.
- Internal organizational knowledge bases.
- Scientific literature exploration.
- Document-based information retrieval.

These are potential applications of the architecture, not claims that every use case has already been deployed.

---

## 🏗️ System Architecture

The project follows an end-to-end Retrieval-Augmented Generation workflow.

```text
Research Papers
      |
      v
Document Processing
      |
      v
Document Chunking
      |
      v
LightRAG Knowledge Index
      |
      v
Entity & Relationship Retrieval
      |
      v
Relevant Research Context
      |
      v
OpenAI LLM Generation
      |
      v
Context-Grounded Answer
      |
      v
RAGAS Evaluation
```

### Core Components

| Component | Technology |
|---|---|
| Application | Streamlit |
| Programming | Python |
| Retrieval | LightRAG |
| Knowledge Representation | Entities & Relationships |
| Language Model | GPT-4o-mini |
| Embeddings | text-embedding-3-small |
| Evaluation | RAGAS |
| Data Format | JSON |
| Deployment | Streamlit Community Cloud |

---

## 📚 Research Knowledge Base

The indexed research collection contains 10 research-paper datasets.

**Research topics include:**

- Retrieval-Augmented Generation
- Self-RAG
- Adaptive-RAG
- GraphRAG
- HYBGRAG
- LightRAG
- CoRAG
- RAGAS
- RAGChecker
- RAG evaluation methodologies

### Knowledge Base Statistics

| Metric | Recorded Value |
|---|---:|
| Research datasets | 10 |
| Preprocessing chunks | 1,047 |
| LightRAG chunks | 213 |
| Entities | 4,393 |
| Relationships | 3,671 |
| Embedding dimensions | 1,536 |

*Preprocessing chunks and LightRAG chunks represent different processing stages.*

---

## 📊 RAGAS Evaluation Results

The system was evaluated using 27 research questions across four RAGAS metrics.

### Final Evaluation Scores

| Evaluation Metric | Score |
|---|---:|
| Faithfulness | 0.7132 |
| Answer Relevancy | 0.9443 |
| Context Precision | 1.0000 |
| Context Recall | 0.9630 |

### Evaluation Summary

| Evaluation Item | Result |
|---|---:|
| Research datasets | 10 |
| Evaluation questions | 27 |
| Metrics per question | 4 |
| Total metric evaluations | 108 |
| Valid evaluations | 108/108 |
| Remaining NaN values | 0 |

**Final evaluation status: PASS**

### Understanding the Metrics

- **Faithfulness:** Measures whether generated claims are supported by retrieved context.
- **Answer Relevancy:** Measures how relevant the generated response is to the question.
- **Context Precision:** Measures the relevance of retrieved information.
- **Context Recall:** Measures whether the retrieved context contains the required information.

These scores represent the recorded evaluation experiment and do not guarantee perfect answers for every future query.

---

## 🔍 Evaluation Engineering

During batch evaluation, 17 Faithfulness records returned NaN because of an evaluation-stage structured-output failure.

Instead of rerunning the entire evaluation:

1. The original evaluation results were preserved.
2. Failed Faithfulness records were isolated.
3. A separate evaluation context was prepared.
4. The 17 failed records were re-evaluated.
5. The final evaluation artifact was validated.

**Final result:** 108 valid metric evaluations with zero remaining NaN values.

Final evaluation artifact:

`ragas_batch_rag002_010_FINAL.json`

---

## 🖥️ Screenshots & Technical Evidence

### System Architecture

![System Architecture](docs/images/system-architecture.png)

### LightRAG Retrieval

![LightRAG Retrieval](docs/images/lightrag-retrieval.png)

### Final RAGAS Evaluation

![RAGAS Evaluation](docs/images/final-ragas-evaluation.png)

### Individual Evaluation Results

![Individual RAGAS Results](docs/images/individual-ragas-results.png)

---

## 📁 Repository Structure

```text
research-intelligence-rag/
│
├── app/
│   └── chatbot.py
│
├── chatbot/
│
├── data/
│   └── metadata/
│       └── papers.json
│
├── docs/
│   └── images/
│
├── src/
│
├── .gitignore
├── requirements.txt
│
├── batch_questions_rag002_010.py
├── lightrag_batch.py
├── prepare_ragas_batch_rag002_010.py
├── prepare_ragas_rag001.py
├── run_ragas_batch_rag002_010.py
├── run_ragas_rag001.py
├── repair_faithfulness_final.py
│
├── ragas_batch_rag002_010_FINAL.json
├── ragas_rag001_data.json
└── ragas_rag001_results.json
```

*Additional application, configuration, evaluation, and deployment files are maintained in their respective directories.*

---

## ⚙️ Technology Stack

**AI & Retrieval**
- Retrieval-Augmented Generation
- LightRAG
- Knowledge Graph Retrieval
- Entity and Relationship Retrieval
- Vector Embeddings

**LLM Integration**
- OpenAI API
- GPT-4o-mini
- text-embedding-3-small

**Evaluation**
- RAGAS 0.4.3
- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

**Application**
- Python
- Streamlit
- JSON
- Git and GitHub

---

## 🔐 Deployment & Configuration

The public application is deployed using Streamlit Community Cloud.

- Python runtime: 3.11
- Application entry point: `app/chatbot.py`
- Knowledge-base storage: GitHub Release asset
- Storage archive: `rag_storage_deploy.zip`
- Storage integrity: SHA256 verification
- API configuration: Visitor-provided key for Live RAG

The application uses request-scoped API-key handling and documented request lifecycle controls.

**Security note:** Never commit API keys, passwords, or other credentials to the repository.

---

## ⚠️ Limitations

- Evaluation currently covers 27 questions.
- The knowledge base is limited to the selected 10 research datasets.
- Automated evaluation does not replace human review.
- Evaluation scores depend on the evaluator model and configuration.
- Retrieval performance depends on document quality and indexing.
- Multilingual retrieval support has not yet been validated.

---

## 🔮 Future Improvements

- Expand the research collection.
- Increase evaluation dataset size.
- Add Arabic and French support.
- Perform multilingual retrieval evaluation.
- Compare alternative retrieval architectures.
- Improve retrieval and generation efficiency.
- Add additional human evaluation.

---

## 👨‍💻 Developer

**Syed Shahed**

AI & Data Solutions Developer

Building custom AI applications, RAG systems, LLM integrations, business automation, and data analytics solutions.

- [GitHub](https://github.com/Syed-SS)
- [LinkedIn](https://www.linkedin.com/in/syedshahed-ai)
- [Fiverr](https://www.fiverr.com/syedss07)

**Interested in custom AI solutions or technical collaborations?**

Open to freelance projects, agency partnerships, and subcontracting opportunities.

---

*Research Intelligence RAG — Research, Retrieval, Generation & Evaluation.*
