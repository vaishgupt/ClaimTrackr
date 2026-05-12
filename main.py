import os
import re
import json
import yaml
from fastapi import FastAPI, Request, Form, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from jinja2 import Environment, FileSystemLoader, select_autoescape
#from fastapi.staticfiles import StaticFiles
from pypdf import PdfReader
from google import genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from langchain_core.documents import Document
# from sklearn.feature_extraction.text import CountVectorizer
# from sklearn.metrics.pairwise import cosine_similarity
import io

# ── Config ──────────────────────────────────────────────────────────────────
CONFIG_PATH = "config.yaml"
with open(CONFIG_PATH) as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

GEMINI_API_KEY = config["GEMINI_API_KEY"]
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY   # needed by langchain-google-genai

# ── App setup ────────────────────────────────────────────────────────────────
app = FastAPI()

# Create Jinja2 environment with fresh settings
jinja_env = Environment(
    loader=FileSystemLoader("templates"),
    autoescape=select_autoescape(["html", "xml"])
)
templates = Jinja2Templates(directory="templates")
templates.env = jinja_env
# app.mount("/static", StaticFiles(directory="static"), name="static")

# ── Constants ────────────────────────────────────────────────────────────────
GENERAL_EXCLUSIONS = [
    "HIV/AIDS", "Parkinson's disease", "Alzheimer's disease",
    "pregnancy", "substance abuse", "self-inflicted injuries",
    "sexually transmitted diseases", "pre-existing conditions"
]

# ── Helpers: PDF ─────────────────────────────────────────────────────────────
def extract_pdf_text(file_bytes: bytes) -> str:
    text = ""
    pdf = PdfReader(io.BytesIO(file_bytes))
    for page in pdf.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text

# ── Helpers: Gemini direct call (bill info) ───────────────────────────────────
def get_bill_info(invoice_text: str) -> dict:
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""Act as an expert in extracting information from medical invoices.
Extract the 'disease' and the 'expense amount'.
Return ONLY valid JSON: {{"disease": "", "expense": ""}}
No markdown, no explanation.

INVOICE DETAILS: {invoice_text}"""

    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt,
        )
        raw = response.text.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(raw)
    except Exception as e:
        error_str = str(e)
        if "503" in error_str or "UNAVAILABLE" in error_str:
            raise Exception("Gemini API is temporarily unavailable due to high demand. Please try again later.")
        if "JSONDecodeError" in str(type(e)):
            raise Exception(f"Failed to parse API response as JSON: {e}")
        raise Exception(f"Error extracting bill information: {e}")

# ── Helpers: FAISS vectorstore ────────────────────────────────────────────────
def build_vectorstore() -> FAISS:
    """Build vectorstore from policy documents. Falls back to default context if no docs found."""
    loader = DirectoryLoader(
        "documents", glob="**/*.pdf",
        show_progress=False, loader_cls=PyPDFLoader
    )
    docs = loader.load()
    
    if not docs:
        # Create fallback document with default policy info
        from langchain_core.documents import Document
        docs = [
            Document(page_content="Required documents for claim approval: Medical receipt, prescription, doctor's report, lab test results, insurance card details"),
            Document(page_content="General exclusion list: HIV/AIDS, Parkinson's disease, Alzheimer's disease, pregnancy, substance abuse, self-inflicted injuries, sexually transmitted diseases, pre-existing conditions")
        ]
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    
    if not chunks:
        raise ValueError("Failed to split documents into chunks.")
    
    # Use text-only Gemini embeddings for policy documents
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return FAISS.from_documents(chunks, embeddings)

def get_context(db: FAISS, query: str) -> str:
    results = db.similarity_search(query)
    return "".join(r.page_content for r in results)

# ── Prompt templates ──────────────────────────────────────────────────────────
MAIN_PROMPT = """You are an AI assistant for verifying health insurance claims.

GUIDELINES:
1. If required documents/info are missing → set INFORMATION = FALSE → REJECT.
2. If the diagnosed disease is in the exclusion list → set EXCLUSION = FALSE → REJECT.

DOCUMENTS FOR CLAIM APPROVAL: {claim_approval_context}
EXCLUSION LIST: {general_exclusion_context}
PATIENT INFO: {patient_info}
MEDICAL BILL: {medical_bill_info}
MAX APPROVABLE AMOUNT: {max_amount}

Generate a detailed report with:
- INFORMATION: TRUE/FALSE
- EXCLUSION: TRUE/FALSE
- Final Decision (Accepted / Rejected)
- Executive Summary
- Introduction
- Claim Details
- Claim Description
- Document Verification
- Document Summary
- Fraud Check Notes
"""

REJECTION_PROMPT = """You are an AI assistant for verifying health insurance claims.
PATIENT INFO: {patient_info}

Generate a rejection report with:
- Executive Summary
- Introduction
- Claim Details
- Claim Description
- Document Verification
- Document Summary

CLAIM MUST BE REJECTED: Patient has {disease} which is in the general exclusion list.
"""

def select_prompt(claim_reason: str, bill_disease: str) -> tuple[str, bool]:
    """Returns (prompt_template_str, is_rejection)"""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    vectorizer = CountVectorizer()
    vectorizer.fit([claim_reason, bill_disease])
    v1 = vectorizer.transform([claim_reason])
    v2 = vectorizer.transform([bill_disease])
    similarity = cosine_similarity(v1, v2)[0][0]

    for excluded in GENERAL_EXCLUSIONS:
        try:
            ve = vectorizer.transform([excluded])
            sim = cosine_similarity(v1, ve)[0][0]
            if float(sim) > 0.4:
                return REJECTION_PROMPT, True
        except Exception:
            continue

    return MAIN_PROMPT, False

# ── Helper: Safe template rendering ───────────────────────────────────────────
def safe_template_response(template_name: str, context: dict) -> HTMLResponse:
    """Safely render templates with error handling"""
    try:
        template = jinja_env.get_template(template_name)
        html = template.render(context)
        return HTMLResponse(content=html)
    except Exception as e:
        # Fallback: return plain HTML with error
        return HTMLResponse(content=f"""
        <html>
        <body style="font-family: Arial; padding: 20px;">
            <h1>Error</h1>
            <p>{e}</p>
            <a href="/">Back</a>
        </body>
        </html>
        """)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return safe_template_response("index.html", {"request": request})


@app.post("/", response_class=HTMLResponse)
async def process_claim(
    request: Request,
    name: str = Form(...),
    address: str = Form(...),
    claim_type: str = Form(...),
    claim_reason: str = Form(...),
    date: str = Form(...),
    medical_facility: str = Form(...),
    total_claim_amount: str = Form(...),
    description: str = Form(...),
    medical_bill: UploadFile = File(...),
):
    context = {
        "request": request,
        "name": name,
        "address": address,
        "claim_type": claim_type,
        "claim_reason": claim_reason,
        "date": date,
        "medical_facility": medical_facility,
        "total_claim_amount": total_claim_amount,
        "description": description,
    }

    # 1. Read uploaded PDF
    file_bytes = await medical_bill.read()
    bill_text = extract_pdf_text(file_bytes)

    if not bill_text.strip():
        context["output"] = "Please upload a valid PDF Consultation Receipt."
        return safe_template_response("result.html", context)

    # 2. Extract bill info via Gemini
    try:
        bill_info = get_bill_info(bill_text)
    except Exception as e:
        context["output"] = f"Could not parse the medical bill: {e}"
        return safe_template_response("result.html", context)

    expense = bill_info.get("expense")
    disease = bill_info.get("disease", "")

    # 3. Amount validation
    if expense is not None:
        try:
            if int(expense) < int(total_claim_amount):
                context["output"] = (
                    "❌ The claimed amount exceeds the billed amount. Claim Rejected."
                )
                return safe_template_response("result.html", context)
        except ValueError:
            pass

    # 4. Build vectorstore & get contexts
    try:
        db = build_vectorstore()
        approval_ctx = get_context(db, "documents required for claim approval")
        exclusion_ctx = get_context(db, "list of all general exclusions")
    except Exception as e:
        context["output"] = f"Error loading policy documents: {e}"
        return safe_template_response("result.html", context)

    # 5. Choose prompt & run LLM chain
    patient_info = (
        f"Name: {name}\nAddress: {address}\nClaim type: {claim_type}\n"
        f"Claim reason: {claim_reason}\nMedical facility: {medical_facility}\n"
        f"Date: {date}\nTotal claim amount: {total_claim_amount}\n"
        f"Description: {description}"
    )

    prompt_str, is_rejection = select_prompt(claim_reason, disease)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        temperature=0.4,
        google_api_key=GEMINI_API_KEY,
    )

    if is_rejection:
        prompt_template = PromptTemplate(
            input_variables=["patient_info", "disease"],
            template=prompt_str
        )
        chain = LLMChain(llm=llm, prompt=prompt_template)
        output = chain.run({"patient_info": patient_info, "disease": disease})
    else:
        prompt_template = PromptTemplate(
            input_variables=[
                "claim_approval_context", "general_exclusion_context",
                "patient_info", "medical_bill_info", "max_amount"
            ],
            template=prompt_str
        )
        chain = LLMChain(llm=llm, prompt=prompt_template)
        output = chain.run({
            "claim_approval_context": approval_ctx,
            "general_exclusion_context": exclusion_ctx,
            "patient_info": patient_info,
            "medical_bill_info": bill_text,
            "max_amount": total_claim_amount,
        })

    output = re.sub(r'\n', '<br>', output)
    context["output"] = output
    return safe_template_response("result.html", context)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8081, reload=True)