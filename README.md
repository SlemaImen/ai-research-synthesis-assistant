# AI Research Synthesis Assistant

A RAG (Retrieval-Augmented Generation) pipeline that ingests academic research papers on Agentic AI, stores them in a ChromaDB vector database, and answers questions grounded in the source material. Includes an LLM-as-a-judge evaluation step that rates answers on groundedness and relevance.

## Architecture

```
PDF papers (zip) --> extract --> chunk (tiktoken) --> embed (text-embedding-ada-002)
                                                          |
                                                     ChromaDB
                                                          |
                                        question --> retrieve top-k --> LLM (gpt-4o-mini) --> answer
                                                                                                |
                                                                              LLM-as-a-judge evaluation
```

## Project Structure

```
research_rag/
  settings.py      # paths, model names, chunking parameters
  config.py        # loads API credentials from config.json or env vars
  ingest.py        # PDF extraction, chunking, embedding, ChromaDB storage
  rag.py           # retriever + QA chain
  evaluation.py    # LLM-as-a-judge (groundedness & relevance)
examples/
  step_02_vectorstore.py   # build the vector store (run once)
  step_03_ask.py           # ask questions interactively
  step_04_evaluate.py      # run evaluation and save report
main.py                    # entry point
```

## Setup

1. **Clone and create a virtual environment**
   ```bash
   git clone https://github.com/<your-username>/ai-research-synthesis-assistant.git
   cd ai-research-synthesis-assistant
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure credentials**

   Create a `config.json` in the project root:
   ```json
   {
     "API_KEY": "your-api-key",
     "OPENAI_API_BASE": "https://your-openai-endpoint/v1"
   }
   ```
   Or set environment variables `OPENAI_API_KEY` and `OPENAI_BASE_URL`.

4. **Add research papers**

   Place a zip file of PDF papers at `data/agentic_ai_research_papers.zip`.

## Usage

```bash
# Step 1: Build the vector store (embeds all papers, run once)
python -m examples.step_02_vectorstore

# Step 2: Ask questions
python -m examples.step_03_ask
python -m examples.step_03_ask "What is an agentic AI system?"

# Step 3: Evaluate answer quality
python -m examples.step_04_evaluate
```

## Configuration

Key settings in `research_rag/settings.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHAT_MODEL` | `gpt-4o-mini` | LLM for Q&A and evaluation |
| `EMBEDDING_MODEL` | `text-embedding-ada-002` | Embedding model |
| `CHUNK_SIZE` | 1000 | Tokens per chunk |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `TOP_K` | 10 | Chunks retrieved per query |

## License

This project is for educational purposes.
