"""
Script to generate the rag_overview.pdf document for the corpus.
Run once: python generate_pdf.py
Requires: pip install fpdf2
"""

from fpdf import FPDF


class PDFDocument(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 10, "Retrieval-Augmented Generation: A Comprehensive Overview", ln=True, align="C")
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def create_pdf():
    pdf = PDFDocument()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # --- Section 1: Introduction ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "1. Introduction to Retrieval-Augmented Generation (RAG)", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, (
        "Retrieval-Augmented Generation (RAG) is a hybrid AI architecture that combines information "
        "retrieval with large language model (LLM) generation to produce accurate, grounded, and "
        "up-to-date responses. RAG was introduced by Lewis et al. in 2020 in the paper 'Retrieval-Augmented "
        "Generation for Knowledge-Intensive NLP Tasks' and has since become the dominant paradigm for "
        "building knowledge-grounded AI systems.\n\n"
        "The core idea behind RAG is simple but powerful: instead of relying solely on the knowledge "
        "stored in an LLM's parameters (which is static and can become outdated), RAG retrieves relevant "
        "documents from an external knowledge base at query time and provides them as context to the LLM. "
        "This allows the model to generate responses that are grounded in specific, verifiable sources "
        "rather than relying on potentially hallucinated information.\n\n"
        "RAG addresses several fundamental limitations of standalone LLMs: knowledge cutoff dates, "
        "hallucination of facts, inability to cite sources, and the high cost of retraining models "
        "to incorporate new information."
    ))
    pdf.ln(4)

    # --- Section 2: RAG Architecture ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "2. RAG Architecture and Pipeline", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, (
        "A typical RAG pipeline consists of two main phases: the indexing phase (offline) and the "
        "query phase (online).\n\n"
        "During the indexing phase, documents are loaded from various sources (PDFs, web pages, databases, "
        "APIs), split into smaller chunks, converted into vector embeddings using an embedding model, "
        "and stored in a vector database. This phase is performed once (or periodically when documents "
        "are updated) and creates the knowledge base that the system will search at query time.\n\n"
        "The query phase involves several steps executed in real time. First, the user's question is "
        "converted into a vector embedding using the same embedding model used during indexing. Second, "
        "the question embedding is used to perform a similarity search against the vector database, "
        "retrieving the top-k most relevant document chunks. Third, the retrieved chunks are formatted "
        "and combined with the original question into a prompt that is sent to the LLM. Finally, the "
        "LLM generates a response based on the provided context and question.\n\n"
        "The key components of a RAG system are: a document loader and chunker, an embedding model, "
        "a vector store, a retriever, a prompt template, and a language model. Each component can be "
        "independently configured and optimized."
    ))
    pdf.ln(4)

    # --- Section 3: Document Chunking ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "3. Document Chunking Strategies", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, (
        "Chunking is the process of splitting documents into smaller pieces that can be individually "
        "embedded and retrieved. The chunking strategy significantly impacts RAG performance because "
        "it determines the granularity of retrieval.\n\n"
        "Fixed-size chunking splits text into chunks of a predetermined number of characters or tokens, "
        "with an overlap between consecutive chunks to preserve context at chunk boundaries. A typical "
        "configuration uses a chunk size of 500 characters with a 50-character overlap. The overlap "
        "ensures that sentences or ideas that span chunk boundaries are captured in at least one chunk.\n\n"
        "Recursive character text splitting is an improved variant that attempts to split on natural "
        "boundaries (paragraphs, sentences, words) before falling back to character-level splitting. "
        "This produces more semantically coherent chunks. LangChain's RecursiveCharacterTextSplitter "
        "uses a hierarchy of separators: double newlines, single newlines, spaces, and finally individual "
        "characters.\n\n"
        "Semantic chunking uses embedding similarity to determine chunk boundaries, grouping sentences "
        "that are semantically related. While this can produce higher-quality chunks, it is more "
        "computationally expensive and harder to implement.\n\n"
        "The optimal chunk size depends on the embedding model and use case. Smaller chunks (200-500 "
        "characters) provide more precise retrieval but may lack sufficient context. Larger chunks "
        "(500-1500 characters) provide more context but may include irrelevant information that dilutes "
        "the embedding quality."
    ))
    pdf.ln(4)

    # --- Section 4: Retrieval Strategies ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "4. Retrieval Strategies and Optimization", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, (
        "The retrieval step is often the bottleneck in RAG system quality. Several strategies can "
        "improve retrieval effectiveness.\n\n"
        "Dense retrieval uses vector embeddings and similarity search to find relevant documents. "
        "This is the standard approach in most RAG systems and works well for semantic similarity "
        "matching. However, dense retrieval can struggle with keyword-heavy queries or queries "
        "that require exact term matching.\n\n"
        "Sparse retrieval uses traditional keyword-based methods like BM25 (Best Matching 25) to "
        "find documents containing the query terms. BM25 is effective for queries where specific "
        "terminology matters but does not capture semantic relationships.\n\n"
        "Hybrid retrieval combines dense and sparse retrieval using reciprocal rank fusion (RRF) "
        "or other score combination methods. This approach often outperforms either method alone "
        "because it captures both semantic and lexical relevance.\n\n"
        "Reranking applies a more sophisticated model (such as a cross-encoder) to re-score the "
        "initial retrieval results. Cross-encoders process the query and document together, enabling "
        "more accurate relevance scoring at the cost of higher computational expense. A typical "
        "approach retrieves 20-50 candidates with a fast bi-encoder and then reranks the top results "
        "with a cross-encoder.\n\n"
        "Metadata filtering allows restricting the search to documents matching specific criteria "
        "(e.g., file type, date range, author). This is essential for multi-source document collections "
        "where the user may want to search only within specific document categories."
    ))
    pdf.ln(4)

    # --- Section 5: Advantages Over Fine-Tuning ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "5. RAG vs Fine-Tuning: When to Use Each", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, (
        "RAG and fine-tuning represent two different approaches to customizing LLM behavior, and "
        "understanding when to use each is critical for building effective AI systems.\n\n"
        "RAG is preferred when the knowledge base changes frequently, when citations and source "
        "attribution are important, when the application requires access to specific documents or "
        "databases, and when the budget for training is limited. RAG does not require any model "
        "training - it works with any off-the-shelf LLM by providing relevant context at query time.\n\n"
        "Fine-tuning is preferred when the model needs to learn a specific style, format, or behavior "
        "pattern, when the task requires specialized domain knowledge that is poorly represented in "
        "the base model's training data, or when latency is critical and the overhead of retrieval "
        "is unacceptable.\n\n"
        "In practice, many production systems combine both approaches: fine-tuning the base model "
        "to follow instructions and format outputs correctly, while using RAG to provide up-to-date, "
        "domain-specific knowledge. This hybrid approach leverages the strengths of both methods.\n\n"
        "The key advantage of RAG over fine-tuning for knowledge-intensive tasks is that updating "
        "the knowledge base is trivial - simply add, remove, or modify documents and re-index them. "
        "With fine-tuning, incorporating new knowledge requires retraining the model, which is "
        "expensive, time-consuming, and risks catastrophic forgetting of previously learned information."
    ))
    pdf.ln(4)

    # --- Section 6: Evaluation ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "6. Evaluating RAG Systems", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, (
        "Evaluating RAG systems requires assessing both the retrieval and generation components "
        "independently and together.\n\n"
        "Retrieval metrics measure how well the system finds relevant documents. Hit Rate (or Recall@k) "
        "measures the fraction of queries for which at least one relevant document appears in the "
        "top-k results. Mean Reciprocal Rank (MRR) measures the average reciprocal of the rank at "
        "which the first relevant document appears. Normalized Discounted Cumulative Gain (nDCG) "
        "accounts for the positions of all relevant documents in the ranked list, giving higher "
        "scores to systems that rank relevant documents higher. Context Precision measures the "
        "fraction of retrieved documents that are actually relevant.\n\n"
        "Generation metrics measure the quality of the LLM's responses. Faithfulness (or groundedness) "
        "measures whether the generated answer is supported by the retrieved context, without "
        "hallucinating information not present in the sources. Answer Relevance measures how well "
        "the answer addresses the original question. Exact Match and F1 scores compare the generated "
        "answer against a ground-truth reference answer at the token level.\n\n"
        "LLM-as-judge is a popular evaluation approach where a language model is used to score the "
        "quality of generated answers along dimensions like faithfulness and relevance. While not "
        "as reliable as human evaluation, LLM-as-judge provides a scalable and reproducible way to "
        "evaluate RAG systems during development and testing."
    ))
    pdf.ln(4)

    # --- Section 7: Production Considerations ---
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "7. Production Deployment Considerations", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, (
        "Deploying a RAG system to production involves several considerations beyond the core pipeline.\n\n"
        "Cost optimization is critical for production RAG systems. The main cost drivers are embedding "
        "computation (during indexing and query time), vector storage, and LLM API calls. Using open-source "
        "embedding models like all-MiniLM-L6-v2 eliminates embedding API costs. Self-hosted vector "
        "databases like ChromaDB eliminate storage costs at small scale. Using efficient LLM providers "
        "like Groq with open-source models like LLaMA 3 minimizes generation costs.\n\n"
        "Latency optimization ensures responsive user experiences. The total query latency includes "
        "embedding the question, searching the vector database, and generating the LLM response. "
        "Vector search is typically fast (under 50ms for small collections), while LLM generation "
        "is the primary latency contributor. Streaming responses can improve perceived latency.\n\n"
        "Monitoring and observability are essential for production systems. Key metrics to track "
        "include query latency percentiles (p50, p95, p99), retrieval hit rates, token usage and "
        "costs, error rates, and user feedback. Logging every query with its metadata enables "
        "debugging and continuous improvement.\n\n"
        "Security considerations include protecting API keys (never hardcoding them, using environment "
        "variables or secret managers), implementing authentication and authorization on the API "
        "layer, sanitizing user inputs to prevent prompt injection attacks, and ensuring that "
        "sensitive documents are not inadvertently exposed through the retrieval system."
    ))

    pdf.output("docs/rag_overview.pdf")
    print("Generated docs/rag_overview.pdf")


if __name__ == "__main__":
    create_pdf()
