"""
FAQ Chatbot v5 - Google GenAI (Modern SDK)
Strategy:
  1. Semantic search on FAQ (sentence-transformers)
  2. score >= 0.5  -> return FAQ answer directly   (source: faq)
  3. score <  0.5  -> New Gemini API with full history + FAQ context (source: gemini)

Run:  uvicorn main:app --reload --port 8000
Open: http://localhost:8000
"""

import os
from google import genai
from google.genai import types
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer, util
import torch

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(title="FAQ Chatbot - Gemini v5", version="5.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
templates = Jinja2Templates(directory="templates")

# ── Config & Client Setup ─────────────────────────────────────────────────────

SIMILARITY_THRESHOLD = 0.50

# Initialize the modern Google GenAI Client automatically from system environment
client = None
if os.getenv("GEMINI_API_KEY"):
    client = genai.Client()
else:
    print("\n[!] WARNING: GEMINI_API_KEY environment variable is not set.")
    print("[!] Please run: set GEMINI_API_KEY=your_key_here  (before launching uvicorn)\n")

# ── FAQ Knowledge Base ────────────────────────────────────────────────────────

FAQ = [
    {
        "question": "What is your return policy?",
        "answer": "We offer a hassle-free 30-day return policy. If you are not satisfied with your purchase, contact us within 30 days of delivery for a free return and full refund. Items must be unused and in their original packaging.",
    },
    {
        "question": "How do I track my order?",
        "answer": "Once your order ships, you will receive a confirmation email with a tracking number. Use it on our Order Tracking page or paste it on the carrier website. Tracking updates appear within 24 hours of shipment.",
    },
    {
        "question": "How can I contact customer support?",
        "answer": "Our support team is available Monday to Friday, 9 AM to 6 PM EST. Email us at support@example.com, call 1-800-555-0199, or use the live chat on our website.",
    },
    {
        "question": "What payment methods do you accept?",
        "answer": "We accept Visa, Mastercard, Amex, Discover, PayPal, Apple Pay, Google Pay, and bank transfers for orders over $500. All transactions are secured with 256-bit SSL encryption.",
    },
    {
        "question": "How long does shipping take?",
        "answer": "Standard shipping takes 5 to 7 business days. Expedited 2 to 3 days and overnight options are available at checkout. International orders typically take 10 to 15 business days.",
    },
    {
        "question": "How do I reset my password or recover my account?",
        "answer": "Click Forgot Password on the login page and enter your account email. You will receive a reset link within a few minutes. For account recovery, email support@example.com with a government-issued ID.",
    },
    {
        "question": "Do you offer discounts or promo codes?",
        "answer": "Yes! Subscribe to our newsletter for a 10% welcome discount. We also run seasonal sales. Apply promo codes at checkout, one code per order, cannot be combined with already-discounted items.",
    },
    {
        "question": "Can I change or cancel my order?",
        "answer": "You can modify or cancel within 1 hour of placing your order via My Orders in your account dashboard. After that window the order enters fulfillment. Contact support immediately if you need urgent changes.",
    },
]

FAQ_CONTEXT = "\n\n".join(f"Q: {f['question']}\nA: {f['answer']}" for f in FAQ)

SYSTEM_PROMPT = f"""You are a helpful, friendly customer support assistant for an e-commerce store.

You have access to this FAQ knowledge base:

---
{FAQ_CONTEXT}
---

Rules:
- Use the FAQ above to answer questions whenever relevant.
- You have full memory of the conversation — use it for follow-up questions and clarifications.
- If the user asks a follow-up like "how many days exactly?" or "what about international orders?", refer back to prior context and elaborate helpfully.
- If a question is completely outside the FAQ scope, politely say you do not have that specific information and suggest contacting support@example.com or calling 1-800-555-0199.
- Keep answers concise, warm, and helpful.
- Never invent details not present in the FAQ.
"""

# ── Load NLP model ────────────────────────────────────────────────────────────

print("Loading sentence-transformer model...")
nlp_model      = SentenceTransformer("all-MiniLM-L6-v2")
faq_questions  = [f["question"] for f in FAQ]
faq_embeddings = nlp_model.encode(faq_questions, convert_to_tensor=True)
print(f"Ready! {len(FAQ)} FAQs embedded. Visit http://localhost:8000")

# ── Schemas ───────────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str   # "user" or "bot"
    text: str

class ChatRequest(BaseModel):
    message: str
    history: list[Message] = []

class ChatResponse(BaseModel):
    answer: str
    source: str
    matched_question: str | None = None
    score: float | None = None

# ── Modern Gemini Fallback ────────────────────────────────────────────────────

def ask_gemini(history: list[Message], latest_user_msg: str) -> str:
    """Send conversation history to Gemini using the modern google-genai SDK."""
    if not os.getenv("GEMINI_API_KEY") or not client:
        return (
            "I could not find a specific answer in my FAQ for that. "
            "Please contact support@example.com or call 1-800-555-0199 for help. "
            "(Tip: Set your GEMINI_API_KEY environment variable in your terminal window first.)"
        )

    # Reconstruct history into modern Content structures
    contents = []
    for msg in history:
        role = "user" if msg.role == "user" else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg.text)]
            )
        )
    
    # Append the incoming new user prompt to the sequence
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=latest_user_msg)]
        )
    )

    # Execute generation call using configuration parameters
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        ),
    )
    return response.text

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    text = req.message.strip()
    if not text:
        return ChatResponse(answer="Please type a message.", source="error")

    # Step 1: Semantic FAQ search
    query_vec  = nlp_model.encode(text, convert_to_tensor=True)
    sims       = util.cos_sim(query_vec, faq_embeddings)[0]
    best_idx   = int(torch.argmax(sims).item())
    best_score = float(sims[best_idx].item())

    print(f"\nQuery : {text!r}")
    print(f"Match : {faq_questions[best_idx]!r}  score={best_score:.4f}")

    # Step 2: High confidence → FAQ answer
    if best_score >= SIMILARITY_THRESHOLD:
        print("Source: FAQ")
        return ChatResponse(
            answer=FAQ[best_idx]["answer"],
            source="faq",
            matched_question=faq_questions[best_idx],
            score=round(best_score, 4),
        )

    # Step 3: Low confidence → Gemini Fallback
    print("Source: Gemini")
    try:
        answer = ask_gemini(req.history, text)
        return ChatResponse(answer=answer, source="gemini", score=round(best_score, 4))
    except Exception as e:
        print(f"Gemini error: {e}")
        return ChatResponse(
            answer="I am sorry, I could not find a precise answer. Please contact support@example.com or call 1-800-555-0199.",
            source="error",
        )