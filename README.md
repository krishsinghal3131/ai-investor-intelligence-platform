# AI Investor Intelligence Platform

A single-file Python prototype for extracting financial information from annual-report PDFs and answering questions using retrieval-augmented generation (RAG).

## Implemented in the current source
- PDF text extraction using `pdfplumber`.
- Text chunking using LangChain's `RecursiveCharacterTextSplitter`.
- Embedding generation through Azure OpenAI.
- Vector document upload and retrieval through Azure AI Search.
- Structured KPI extraction using GPT-4o JSON responses.
- PostgreSQL persistence for companies, reports and extracted KPIs.
- FastAPI application routes and a RAG question-answering path.

## Technology
Python, FastAPI, Pydantic Settings, PostgreSQL/psycopg2, pdfplumber, LangChain text splitters, Azure OpenAI and Azure AI Search.

## Source layout
The current implementation is stored in the extensionless file `Source code`. It is a single-file prototype rather than a packaged Python application.

## Setup status
The repository does not currently include a dependency lockfile, `requirements.txt`, database schema migrations, sample annual reports, or the `static/` and `templates/` directories mounted by the FastAPI application. Therefore a reproducible end-to-end setup cannot be guaranteed from this repository alone.

Before running, install the imports used by the source, configure Azure OpenAI, Azure AI Search and PostgreSQL environment variables, and supply the required static/template directories. Do not use the placeholder database password in production; provide a strong secret through the environment.

## Security and data
Never commit Azure keys, database passwords, customer documents or other confidential financial data. Treat extracted financial information as unverified until checked against the source report.

## Limitations
This repository documents the code currently committed. It does not claim production readiness, validated financial advice, measured extraction accuracy or successful deployment.

## License
No license file is currently present.
