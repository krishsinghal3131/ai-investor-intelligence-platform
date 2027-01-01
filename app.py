"""
InvestorAI - AI-Powered Financial Intelligence Platform
=======================================================
Complete End-to-End RAG System
Single File Implementation

Features:
- PDF Text Extraction
- Semantic Chunking
- Azure OpenAI Embeddings
- Vector Search (Azure AI Search)
- GPT-4o KPI Extraction
- PostgreSQL Storage
- RAG Chat Engine
- FastAPI Server
"""

# ============================================
# IMPORTS
# ============================================
import os
import json
import shutil
from typing import List, Optional

# FastAPI
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import JSONResponse

# Database
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT

# PDF Parsing
import pdfplumber

# AI / Embeddings
from openai import AzureOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Azure Search
from azure.search.documents import SearchClient
from azure.core.credentials import AzureKeyCredential

# Pydantic
from pydantic import BaseModel
from pydantic_settings import BaseSettings

# ============================================
# CONFIGURATION
# ============================================
class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    # Database
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_NAME: str = os.getenv("DB_NAME", "investor_db")
    DB_USER: str = os.getenv("DB_USER", "admin")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "password")
    
    # Azure OpenAI
    AZURE_OPENAI_ENDPOINT: str = os.getenv("AZURE_OPENAI_ENDPOINT", "")
    AZURE_OPENAI_KEY: str = os.getenv("AZURE_OPENAI_KEY", "")
    AZURE_OPENAI_VERSION: str = os.getenv("AZURE_OPENAI_VERSION", "2024-02-01")
    
    # Azure AI Search
    SEARCH_ENDPOINT: str = os.getenv("SEARCH_ENDPOINT", "")
    SEARCH_KEY: str = os.getenv("SEARCH_KEY", "")
    SEARCH_INDEX: str = os.getenv("SEARCH_INDEX", "investor-index")
    
    @property
    def azure_client(self):
        return AzureOpenAI(
            azure_endpoint=self.AZURE_OPENAI_ENDPOINT,
            api_key=self.AZURE_OPENAI_KEY,
            api_version=self.AZURE_OPENAI_VERSION
        )
    
    class Config:
        env_file = ".env"

settings = Settings()

# ============================================
# DATA MODELS
# ============================================
class KPIs(BaseModel):
    """Financial KPIs extracted from annual reports."""
    revenue: Optional[int] = None
    net_income: Optional[int] = None
    operating_income: Optional[int] = None
    cash_flow: Optional[int] = None
    total_assets: Optional[int] = None
    total_liabilities: Optional[int] = None
    top_risks: Optional[List[str]] = []
    top_growth_drivers: Optional[List[str]] = []

# ============================================
# DATABASE LAYER
# ============================================
class DatabaseManager:
    """Manages PostgreSQL database operations."""
    
    @staticmethod
    def create_database(db_name, host, user, password):
        """Creates a new PostgreSQL database if it doesn't exist."""
        conn = psycopg2.connect(
            host=host,
            port="5432",
            database="postgres",
            user=user,
            password=password,
            sslmode="require"
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s",
            (db_name,)
        )
        if not cursor.fetchone():
            cursor.execute(f"CREATE DATABASE {db_name}")
            print(f"Database '{db_name}' created!")
        else:
            print(f"Database '{db_name}' already exists.")
        cursor.close()
        conn.close()
    
    @staticmethod
    def get_connection(host, db_name, user, password):
        """Returns a connection to the specified database."""
        return psycopg2.connect(
            host=host,
            port="5432",
            database=db_name,
            user=user,
            password=password,
            sslmode="require"
        )
    
    @staticmethod
    def create_tables(connection):
        """Creates all required tables."""
        cursor = connection.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS companies (
                id SERIAL PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                ticker VARCHAR(50),
                sector VARCHAR(100),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                id SERIAL PRIMARY KEY,
                company_id INTEGER REFERENCES companies(id),
                year INTEGER,
                file_path VARCHAR(500),
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kpis (
                id SERIAL PRIMARY KEY,
                report_id INTEGER REFERENCES reports(id),
                revenue BIGINT,
                net_income BIGINT,
                operating_income BIGINT,
                cash_flow BIGINT,
                total_assets BIGINT,
                total_liabilities BIGINT,
                top_risks TEXT[],
                top_growth_drivers TEXT[],
                extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        connection.commit()
        cursor.close()
        print("All tables created!")
    
    @staticmethod
    def save_kpis(connection, report_id, kpis):
        """Saves AI-extracted KPIs to database."""
        cursor = connection.cursor()
        query = """
        INSERT INTO kpis (
            report_id, revenue, net_income, operating_income,
            cash_flow, total_assets, total_liabilities,
            top_risks, top_growth_drivers
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        cursor.execute(query, (
            report_id,
            kpis.get('revenue'),
            kpis.get('net_income'),
            kpis.get('operating_income'),
            kpis.get('cash_flow'),
            kpis.get('total_assets'),
            kpis.get('total_liabilities'),
            kpis.get('top_risks', []),
            kpis.get('top_growth_drivers', [])
        ))
        connection.commit()
        cursor.close()
        print("KPIs saved!")

# ============================================
# PDF INGESTION
# ============================================
class PDFProcessor:
    """Handles PDF text extraction."""
    
    @staticmethod
    def extract_text(pdf_path):
        """Extracts all text from a PDF file."""
        full_text = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n\n"
        return full_text

# ============================================
# RAG PIPELINE
# ============================================
class RAGPipeline:
    """Handles document chunking, embeddings, and vector storage."""
    
    @staticmethod
    def create_chunks(text, chunk_size=1000, chunk_overlap=200):
        """Splits text into semantic chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        return splitter.split_text(text)
    
    @staticmethod
    def get_embeddings(texts, azure_client):
        """Converts text to embedding vectors."""
        response = azure_client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]
    
    @staticmethod
    def upload_to_search(chunks, embeddings, endpoint, key, index_name):
        """Uploads documents to Azure AI Search."""
        search_client = SearchClient(
            endpoint=endpoint,
            index_name=index_name,
            credential=AzureKeyCredential(key)
        )
        documents = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            doc = {
                "id": str(i),
                "content": chunk,
                "content_vector": embedding
            }
            documents.append(doc)
        search_client.upload_documents(documents)
        print(f"Uploaded {len(documents)} documents")

# ============================================
# AI / LLM LAYER
# ============================================
class AIExtractor:
    """Handles AI-powered KPI extraction and chat."""
    
    @staticmethod
    def extract_kpis(report_text, azure_client):
        """Extracts 8 financial KPIs using GPT-4o."""
        prompt = f"""
        You are a senior financial analyst. Extract these KPIs from the annual report:
        1. revenue: Total annual revenue (number only)
        2. net_income: Net profit after all expenses (number only)
        3. operating_income: Profit from core business (number only)
        4. cash_flow: Cash generated from operations (number only)
        5. total_assets: Total company assets (number only)
        6. total_liabilities: Total debts and obligations (number only)
        7. top_risks: List of top 3 risk factors
        8. top_growth_drivers: List of top 3 growth drivers
        Return ONLY a valid JSON object with these exact keys.
        Do not include any other text.
        Report text:
        {report_text[:15000]}
        """
        response = azure_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a financial analyst."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    
    @staticmethod
    def chat_with_ai(user_question, search_client, azure_client):
        """Answers questions using RAG."""
        # Get embedding for question
        question_embedding = RAGPipeline.get_embeddings([user_question], azure_client)[0]
        
        # Search similar chunks
        results = search_client.search(
            search_text=user_question,
            vector_queries=[{
                "kind": "vector",
                "vector": question_embedding,
                "fields": "content_vector",
                "k": 5
            }]
        )
        
        # Build context
        context = "\n\n".join([doc['content'] for doc in results])
        
        # Generate answer
        prompt = f"""
        Use the following information to answer the question.
        If the answer is not in the provided information, say "I don't have that information."
        Information:
        {context}
        Question: {user_question}
        """
        response = azure_client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

# ============================================
# FASTAPI APPLICATION
# ============================================
app = FastAPI(title="InvestorAI - AI Financial Intelligence")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize database on startup
@app.on_event("startup")
async def startup_event():
    DatabaseManager.create_database(
        db_name=settings.DB_NAME,
        host=settings.DB_HOST,
        user=settings.DB_USER,
        password=settings.DB_PASSWORD
    )
    conn = DatabaseManager.get_connection(
        host=settings.DB_HOST,
        db_name=settings.DB_NAME,
        user=settings.DB_USER,
        password=settings.DB_PASSWORD
    )
    DatabaseManager.create_tables(conn)
    conn.close()

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        upload_dir = "data/raw_pdfs"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        text = PDFProcessor.extract_text(file_path)
        chunks = RAGPipeline.create_chunks(text)
        embeddings = RAGPipeline.get_embeddings(chunks, settings.azure_client)
        
        RAGPipeline.upload_to_search(
            chunks, embeddings,
            settings.SEARCH_ENDPOINT,
            settings.SEARCH_KEY,
            settings.SEARCH_INDEX
        )
        
        kpis = AIExtractor.extract_kpis(text, settings.azure_client)
        
        conn = DatabaseManager.get_connection(
            host=settings.DB_HOST,
            db_name=settings.DB_NAME,
            user=settings.DB_USER,
            password=settings.DB_PASSWORD
        )
        DatabaseManager.save_kpis(conn, report_id=1, kpis=kpis)
        conn.close()
        
        return JSONResponse({
            "status": "success",
            "message": "Report processed successfully",
            "kpis": kpis
        })
        
    except Exception as e:
        return JSONResponse({
            "status": "error",
            "message": str(e)
        }, status_code=500)

@app.get("/dashboard/{report_id}")
async def get_dashboard(report_id: int):
    try:
        conn = DatabaseManager.get_connection(
            host=settings.DB_HOST,
            db_name=settings.DB_NAME,
            user=settings.DB_USER,
            password=settings.DB_PASSWORD
        )
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM kpis WHERE report_id = %s", (report_id,))
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return JSONResponse({"status": "success", "data": result})
        return JSONResponse({"status": "not_found", "message": "No KPIs found"})
        
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

@app.post("/chat")
async def chat_endpoint(question: str = Form(...)):
    try:
        search_client = SearchClient(
            endpoint=settings.SEARCH_ENDPOINT,
            index_name=settings.SEARCH_INDEX,
            credential=AzureKeyCredential(settings.SEARCH_KEY)
        )
        
        answer = AIExtractor.chat_with_ai(
            user_question=question,
            search_client=search_client,
            azure_client=settings.azure_client
        )
        
        return JSONResponse({
            "status": "success",
            "question": question,
            "answer": answer
        })
        
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)

# ============================================
# MAIN ENTRY POINT
# ============================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
