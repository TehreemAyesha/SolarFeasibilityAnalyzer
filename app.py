# app.py
# ===========================
# Solar Feasibility Analyzer with RAG Chatbot
# ===========================

import math
import requests
import json
import numpy as np
import pandas as pd
from geopy.geocoders import Nominatim
import gradio as gr
from datetime import datetime
import os
import io
from typing import List, Dict, Tuple

# ---------- RAG / PDF / Embedding imports ----------
import gdown
import PyPDF2
from sentence_transformers import SentenceTransformer
import faiss

# ---------- PARAMETERS / DEFAULTS ----------
MARLA_TO_SQFT = 272.25
DEFAULT_PANEL_WATT = 400
AREA_PER_KW_M2 = 6.0
PANEL_EFFICIENCY = 0.18
COST_PER_KW_USD = 1000
COST_PER_KW_PKR = 300000
INVERTER_COST_PER_KW = 200
BATTERY_COST_PER_KWH_USD = 200
GENERATOR_COST_PER_KW_USD = 150
BOS_PERCENT = 0.15

DEFAULT_TARIFF_USD_PER_KWH = 0.12
DEFAULT_TARIFF_PKR_PER_KWH = 60

# ---------- Gemini Setup ----------
import google.generativeai as genai
genai.configure(api_key="AIzaSyCdfUNkrHnX3JJPPTXSuNuzi-uWiAM7aHI")
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

# ---------- Globals ----------
last_results = None
RAG_INDEX = None
RAG_META = []
RAG_EMBEDDER = None
RAG_DIM = None
RAG_INITIALIZED = False
RAG_DOC_SOURCES = [
    "https://drive.google.com/file/d/1uRo4YxlCBq9Jqi73ntzNG-tWU-LPS0ig/view?usp=sharing",
    "https://drive.google.com/file/d/1X6fBanKS6AC-gGsbksQ-B9YzQOj3nj3/view?usp=sharing"
]

# =====================================================
# RAG functions
# =====================================================
def download_and_extract_text(url):
    file_id = url.split("/d/")[1].split("/")[0]
    out = f"{file_id}.pdf"
    gdown.download(f"https://drive.google.com/uc?id={file_id}", out, quiet=False)
    text = ""
    with open(out, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def init_rag():
    global RAG_INDEX, RAG_EMBEDDER, RAG_META, RAG_DIM, RAG_INITIALIZED
    texts = []
    for u in RAG_DOC_SOURCES:
        try:
            t = download_and_extract_text(u)
            texts.append((u, t))
        except:
            pass
    RAG_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = RAG_EMBEDDER.encode([t[1] for t in texts])
    RAG_DIM = embeddings.shape[1]
    RAG_INDEX = faiss.IndexFlatL2(RAG_DIM)
    RAG_INDEX.add(embeddings)
    RAG_META = [t[0] for t in texts]
    RAG_INITIALIZED = True

def rag_query(query, top_k=2):
    global RAG_INITIALIZED
    if not RAG_INITIALIZED:
        init_rag()
    q_emb = RAG_EMBEDDER.encode([query])
    D, I = RAG_INDEX.search(q_emb, top_k)
    ctx = []
    for idx in I[0]:
        ctx.append(RAG_META[idx])
    return ctx

# =====================================================
# Chatbot function
# =====================================================
def chatbot_fn(message, history):
    try:
        contexts = rag_query(message)
        context_text = "\n".join(contexts)
        prompt = f"User question: {message}\n\nRelevant documents:\n{context_text}\n\nAnswer:"
        if gemini_model:
            response = gemini_model.generate_content(prompt)
            return response.text
        else:
            return "LLM not available."
    except Exception as e:
        return f"Error: {str(e)}"

# =====================================================
# Solar calculation function (simplified example)
# =====================================================
def solar_calculator(area_marla, sanctioned_load_kw, avg_daily_units):
    area_sqft = area_marla * MARLA_TO_SQFT
    area_m2 = area_sqft * 0.092903
    capacity_kw = area_m2 / AREA_PER_KW_M2
    if sanctioned_load_kw > 0:
        capacity_kw = min(capacity_kw, sanctioned_load_kw)
    monthly_gen_kwh = capacity_kw * 4.5 * 30
    monthly_savings_pkr = monthly_gen_kwh * DEFAULT_TARIFF_PKR_PER_KWH
    return {
        "Area (sqft)": area_sqft,
        "Capacity (kW)": round(capacity_kw, 2),
        "Monthly Generation (kWh)": round(monthly_gen_kwh, 2),
        "Monthly Savings (PKR)": round(monthly_savings_pkr, 2)
    }

# =====================================================
# Gradio Interface
# =====================================================
with gr.Blocks() as demo:
    gr.Markdown("# ☀️ Solar Feasibility Analyzer")
    gr.Markdown("AI-powered tool to assess solar potential, costs, and savings for your property.")
    
    with gr.Tab("Solar Calculator"):
        area = gr.Number(label="Area (marla)", value=5)
        sanctioned = gr.Number(label="Sanctioned Load (kW)", value=5)
        units = gr.Number(label="Average Daily Units", value=20)
        output = gr.JSON(label="Results")
        btn = gr.Button("Calculate")
        btn.click(solar_calculator, [area, sanctioned, units], output)
    
    with gr.Tab("Chatbot"):
        chatbot = gr.ChatInterface(chatbot_fn)

# =====================================================
# Launch
# =====================================================
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
