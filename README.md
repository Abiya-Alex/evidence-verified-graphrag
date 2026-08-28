# Evidence-Verified GraphRAG Research Agent

A research assistant for scientific PDFs using Pinecone dense retrieval, BM25, knowledge-graph retrieval, LangChain orchestration, grounded generation, claim-level verification, completeness checks, and confidence-aware abstention.

## Architecture

`PDF upload → page-aware chunks → Sentence Transformers → Pinecone + BM25 → NetworkX GraphRAG → LangChain retriever → evidence adequacy → grounded answer → claim verification → completeness/revision/abstention`

## Project structure

```text
evidence_verified_graphrag_project/
├── notebooks/
│   └── Evidence_Verified_GraphRAG_Final_LangChain.ipynb
├── src/evidence_graphrag/
│   ├── __init__.py
│   ├── settings.py
│   ├── pipeline.py
│   └── app.py
├── tests/
│   └── test_project_structure.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── run_app.py
```

## Run locally

1. Create a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Set `GEMINI_API_KEY` and `PINECONE_API_KEY` in your environment.
4. Install the package in editable mode with `pip install -e .`.
5. Start the app with `python run_app.py`.
6. Upload PDFs and index them through the Gradio **Upload and Index** tab.

The original working Colab notebook is preserved under `notebooks/` as a reference implementation.

## Notes

- Text-based PDFs are supported; OCR is not currently included.
- Pinecone persists dense vectors remotely, while BM25 and graph state are rebuilt in the running process.
- Development benchmark numbers should be described as preliminary results on the labelled five-paper development set, not as universal performance claims.
