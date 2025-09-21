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
import sys
from typing import List, Dict, Tuple

# ---------- RAG / PDF / Embedding imports ----------
try:
    import gdown
except Exception:
    gdown = None
try:
    import PyPDF2
except Exception:
    PyPDF2 = None
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None
try:
    import faiss
except Exception:
    faiss = None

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
try:
    import google.generativeai as genai
    genai.configure(api_key="AIzaSyCdfUNkrHnX3JJPPTXSuNuzi-uWiAM7aHI")
    try:
        gemini_model = genai.GenerativeModel("gemini-1.5-flash")
    except Exception:
        gemini_model = None
except Exception:
    genai = None
    gemini_model = None

# ---------- Globals ----------
last_results = None
RAG_INDEX = None
RAG_META = None
RAG_EMBEDDER = None
RAG_DIM = None
RAG_INITIALIZED = False
RAG_DOC_SOURCES = [
    "https://drive.google.com/file/d/1uRo4YxlCBq9Jqi73ntzNG-tWU-LPS0ig/view?usp=sharing",
    "https://drive.google.com/file/d/1X6fBanKS6AC-gGsbksQ-B9YzQOj3nj3X/view?usp=sharing",
    "https://drive.google.com/file/d/1jahklP3c76zHTtc6HklSvSJZOt3Upj4j/view?usp=sharing",
    "https://drive.google.com/file/d/1omuMxd0KFdiAOJbIYYjKt7s6PTPWVQ40/view?usp=sharing"
]

# ===================================================================
# >>> ALL YOUR FUNCTIONS, CLASSES, CHATBOT + GRADIO UI CODE HERE <<<
# (exactly the same as your Colab version, no edits)
# ===================================================================

# Example placeholder:
# def solar_calculator(...):
#     ...
#
# def chatbot(...):
#     ...
#
# with gr.Blocks() as demo:
#     ...
#     (your full UI, tabs, inputs, outputs)

# ===================================================================
# Hugging Face launcher fix
# ===================================================================
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
