DEMO_CATALOGUE = [
    {
        "id": 1,
        "category": "Adaptive RAG",
        "title": "Query Complexity",
        "question": "What are the three query complexity levels used by Adaptive-RAG?",
        "answer": (
            "Adaptive-RAG uses a classifier to assign incoming queries "
            "to three complexity levels:\n\n"
            "**Level A — Straightforward:** Answerable directly by the "
            "LLM without retrieval.\n\n"
            "**Level B — Moderate:** Requires at least a single-step "
            "retrieval approach.\n\n"
            "**Level C — Complex:** Requires a multi-step retrieval "
            "approach.\n\n"
            "The classifier is a smaller language model trained to "
            "predict the appropriate complexity level."
        ),
        "source": "RAG-004.txt",
        "paper": "Adaptive-RAG",
    },
    {
        "id": 2,
        "category": "GraphRAG",
        "title": "Main Workflow",
        "question": "What are the three main stages of the GraphRAG workflow?",
        "answer": (
            "The three main stages are:\n\n"
            "1. **Graph-Based Indexing**\n"
            "2. **Graph-Guided Retrieval**\n"
            "3. **Graph-Enhanced Generation**"
        ),
        "source": "RAG-005.txt",
        "paper": "GraphRAG Survey",
    },
    {
        "id": 3,
        "category": "GraphRAG",
        "title": "Graph Retrieval",
        "question": "How does GraphRAG use graph data during retrieval and generation?",
        "answer": (
            "GraphRAG retrieves relevant graph elements from a "
            "pre-constructed graph database, including nodes, triples, "
            "paths and subgraphs. These elements provide relational "
            "information that supports the answer-generation process."
        ),
        "source": "RAG-005.txt",
        "paper": "GraphRAG Survey",
    },
    {
        "id": 4,
        "category": "Hybrid RAG",
        "title": "HYBGRAG Architecture",
        "question": "What are the main components of the HYBGRAG architecture?",
        "answer": (
            "HYBGRAG consists of two main components:\n\n"
            "- **Retriever Bank:** Handles textual and relational retrieval.\n"
            "- **Critic Module:** Provides feedback to refine question routing."
        ),
        "source": "RAG-006.txt",
        "paper": "HYBGRAG",
    },
    {
        "id": 5,
        "category": "Hybrid RAG",
        "title": "STARK Benchmark",
        "question": "What improvement did HYBGRAG achieve on the STARK benchmark?",
        "answer": (
            "HYBGRAG reported the following relative Hit@1 improvements:\n\n"
            "- **47%** on STARK-MAG.\n"
            "- **55%** on STARK-PRIME.\n"
            "- **51%** average relative improvement across the two benchmarks."
        ),
        "source": "RAG-006.txt",
        "paper": "HYBGRAG",
    },
    {
        "id": 6,
        "category": "LightRAG",
        "title": "Dual-Level Retrieval",
        "question": "What are the two retrieval levels in LightRAG?",
        "answer": (
            "LightRAG uses dual-level retrieval:\n\n"
            "**Low-Level Retrieval:** Focuses on specific entities "
            "and their associated attributes and relationships.\n\n"
            "**High-Level Retrieval:** Focuses on broader topics "
            "and overarching themes."
        ),
        "source": "RAG-007.txt",
        "paper": "LightRAG",
    },
    {
        "id": 7,
        "category": "RAG Evaluation",
        "title": "CoRAG Decoding",
        "question": "What are the three test-time decoding strategies used by CoRAG?",
        "answer": (
            "The three test-time decoding strategies are:\n\n"
            "1. **Greedy Decoding**\n"
            "2. **Best-of-N Sampling**\n"
            "3. **Tree Search**"
        ),
        "source": "RAG-008.txt",
        "paper": "CoRAG",
    },
    {
        "id": 8,
        "category": "RAG Evaluation",
        "title": "Incorrect Response Claims",
        "question": "What three types of incorrect response claims does RAGCHECKER identify?",
        "answer": (
            "RAGCHECKER identifies three types:\n\n"
            "1. **Relevant Noise Sensitivity**\n"
            "2. **Irrelevant Noise Sensitivity**\n"
            "3. **Hallucination**"
        ),
        "source": "RAG-010.txt",
        "paper": "RAGCHECKER",
    },
    {
        "id": 9,
        "category": "RAG Evaluation",
        "title": "Retriever Effectiveness",
        "question": "How does RAGCHECKER assess retriever effectiveness?",
        "answer": (
            "RAGCHECKER uses diagnostic metrics, including:\n\n"
            "**Claim Recall:** The proportion of ground-truth claims "
            "covered by retrieved chunks.\n\n"
            "**Context Precision:** The proportion of retrieved chunks "
            "that contain at least one ground-truth claim.\n\n"
            "These metrics help assess whether the retriever returns "
            "useful evidence."
        ),
        "source": "RAG-010.txt",
        "paper": "RAGCHECKER",
    },
    {
        "id": 10,
        "category": "RAG Evaluation",
        "title": "RAGCHECKER Contribution",
        "question": "What is the main contribution of the RAGCHECKER framework?",
        "answer": (
            "RAGCHECKER provides fine-grained diagnostic metrics for "
            "evaluating retriever and generator modules. It helps identify "
            "where errors originate in a RAG pipeline."
        ),
        "source": "RAG-010.txt",
        "paper": "RAGCHECKER",
    },
]
