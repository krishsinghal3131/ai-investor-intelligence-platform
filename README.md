# AI Investor Intelligence Platform

A single-file Python prototype for extracting financial information from annual-report PDFs and answering questions with retrieval-augmented generation (RAG).

## Implemented in the current source
- PDF text extraction using `pdfplumber`.
- Text chunking using LangChain's `RecursiveCharacterTextSplitter`.
- Embeddings through Azure OpenAI.
- Vector document upload and retrieval through Azure AI Search.
- Structured KPI extraction using GPT-4o JSON responses.
- PostgreSQL persistence for companies, reports and extracted KPIs.
- FastAPI routes and a RAG question-answering path.

## Technology
Python, FastAPI, PostgreSQL/psycopg2, pdfplumber, LangChain, Azure OpenAI and Azure AI Search.

## Quick start
Python 3.10+ is recommended.

```bash
git clone https://github.com/krishsinghal3131/ai-investor-intelligence-platform.git
cd ai-investor-intelligence-platform
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Configure the Azure OpenAI, Azure AI Search and PostgreSQL settings referenced in `app.py` using environment variables. Do not commit credentials. The source mounts `static/` and `templates/`; those directories are not currently tracked, so the full web application may not start until they are supplied. A PostgreSQL database and schema are also required.

## Repository structure
```text
app.py           FastAPI/RAG prototype
requirements.txt Python dependency ranges
```

## Security and data
Never commit Azure keys, database passwords, customer documents or confidential financial data. Treat extracted financial information as unverified until checked against the source report.

## Validation
GitHub Actions performs a Python syntax compilation check only. It does not verify Azure connectivity, database migrations, PDF extraction quality or end-to-end application behaviour.

## Limitations
This is a prototype, not a production financial-advice system. No measured extraction accuracy, validated financial recommendations or successful deployment is claimed. The project still needs schema migrations, sample fixtures, static/template assets and integration tests.

## License
No license file is currently present.
