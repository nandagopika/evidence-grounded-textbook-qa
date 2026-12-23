"""Evidence-Grounded Textbook Question Answering (RAG + LLM).

Top-level package. Sub-packages:
    ingestion     PDF extraction, cleaning, chunking
    language      Telugu/English detection and translation
    indexing      embeddings, FAISS vector store, BM25 index, index persistence
    retrieval     dense / sparse / hybrid (RRF) retrieval
    generation    LLM clients (Gemini), prompts, answer generators
    verification  claim-level verification, citation validation, sufficiency checks
    pipelines     the four QA systems (no-RAG, semantic RAG, hybrid RAG, hybrid+verification)
    documents     document registry / upload management
    evaluation    metrics, datasets, runner, reports
"""

__version__ = "1.0.0"
