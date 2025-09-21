# Full modified code (original features preserved)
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
import gc

# ---------- RAG / PDF / Embedding imports ----------
# Keep lazy imports handled in build routine; try imports here but allow None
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
# (You provided a key earlier; this code will attempt to initialize Gemini if package available)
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
last_results = None  # will hold last compute_system() output for chatbot to reference

# RAG globals (kept None until user chooses to init)
RAG_INDEX = None
RAG_META = None
RAG_EMBEDDER = None
RAG_DIM = None
RAG_INITIALIZED = False
RAG_DOC_SOURCES = [
    # list of drive share URLs provided by user
    "https://drive.google.com/file/d/1uRo4YxlCBq9Jqi73ntzNG-tWU-LPS0ig/view?usp=sharing",
    "https://drive.google.com/file/d/1X6fBanKS6AC-gGsbksQ-B9YzQOj3nj3X/view?usp=sharing",
    "https://drive.google.com/file/d/1jahklP3c76zHTtc6HklSvSJZOt3Upj4j/view?usp=sharing",
    "https://drive.google.com/file/d/1omuMxd0KFdiAOJbIYYjKt7s6PTPWVQ40/view?usp=sharing"
]

# ---------- Helpers ----------
def marla_to_sqft(marla):
    return marla * MARLA_TO_SQFT

def sqft_to_m2(sqft):
    return sqft * 0.092903

def get_coordinates(address, timeout=10):
    if not address or address.strip() == "":
        return None, None
    geolocator = Nominatim(user_agent="renewable_feas_app", timeout=timeout)
    try:
        loc = geolocator.geocode(address)
        if loc:
            return float(loc.latitude), float(loc.longitude)
    except Exception as e:
        print("Geocoding error:", e)
    return None, None

# ---------- NASA Irradiance ----------
def fetch_monthly_irradiance_nasa(lat, lon):
    try:
        url = (
            "https://power.larc.nasa.gov/api/temporal/climatology/point"
            f"?parameters=ALLSKY_SFC_SW_DWN&community=RE&longitude={lon}&latitude={lat}&format=JSON"
        )
        r = requests.get(url, timeout=12)
        r.raise_for_status()
        data = r.json()
        monthly = data["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]

        days = [31,28,31,30,31,30,31,31,30,31,30,31]
        months = ["JAN","FEB","MAR","APR","MAY","JUN",
                  "JUL","AUG","SEP","OCT","NOV","DEC"]

        monthly_vals = {}
        annual = 0.0
        for i, m in enumerate(months):
            val = monthly.get(m)
            if val is None:
                raise ValueError("Missing month in NASA response")
            month_kwh_m2 = float(val) * days[i]
            monthly_vals[m] = month_kwh_m2
            annual += month_kwh_m2

        return monthly_vals, annual
    except Exception as e:
        print("NASA POWER fetch failed:", e)
        return None, None

# ---------- Shading Logic ----------
def shading_factor_multi(front, back, left, right, roof_height_m, orientation_deg):
    if roof_height_m is None:
        return 0.0

    def side_loss(neighbor_h):
        if neighbor_h <= roof_height_m:
            return 0.05
        diff = neighbor_h - roof_height_m
        return min(0.05 + 0.05 * diff, 0.60)

    orientation_deg = orientation_deg % 360
    if 135 <= orientation_deg < 225:   # Facing South
        main_loss = side_loss(front)
    elif 315 <= orientation_deg or orientation_deg < 45:  # Facing North
        main_loss = side_loss(back)
    elif 45 <= orientation_deg < 135:  # Facing East
        main_loss = side_loss(right)
    else:  # Facing West
        main_loss = side_loss(left)

    side_contrib = (side_loss(left) + side_loss(right)) * 0.25
    return min(main_loss + side_contrib, 0.60)

def orientation_factor_deg(roof_orientation_deg):
    if roof_orientation_deg is None:
        return 1.0
    d = abs(roof_orientation_deg - 180)
    if d > 180:
        d = 360 - d
    penalty = min((d / 180.0) * 0.30, 0.30)
    return 1.0 - penalty

# ---------- Core sizing & costing ----------
def compute_system(
    address, lat, lon,
    house_area_type, house_area_value,
    roof_area_sqft_input,
    roof_height_m,
    front_height_m, back_height_m, left_height_m, right_height_m,
    orientation_deg,
    sanctioned_load_kw,
    avg_daily_full_load_hours,
    budget,
    currency,
    preferred_system
):
    if (lat is None or lon is None) and address:
        lat, lon = get_coordinates(address)

    if roof_area_sqft_input and roof_area_sqft_input > 0:
        roof_area_sqft = roof_area_sqft_input
    else:
        if house_area_type == "marla" and house_area_value:
            house_sqft = marla_to_sqft(house_area_value)
            roof_area_sqft = house_sqft * 0.7
        elif house_area_type == "sqft" and house_area_value:
            roof_area_sqft = house_area_value * 0.7
        else:
            roof_area_sqft = 100.0

    monthly_irradiance, annual_irradiance = (None, None)
    if lat is not None and lon is not None:
        monthly_irradiance, annual_irradiance = fetch_monthly_irradiance_nasa(lat, lon)
    if annual_irradiance is None:
        annual_irradiance = 1700.0
        monthly_irradiance = {m: annual_irradiance / 12 for m in
                              ["JAN","FEB","MAR","APR","MAY","JUN",
                               "JUL","AUG","SEP","OCT","NOV","DEC"]}

    annual_kwh_per_kw = annual_irradiance * PANEL_EFFICIENCY * AREA_PER_KW_M2

    shading_loss = shading_factor_multi(front_height_m, back_height_m, left_height_m,
                                        right_height_m, roof_height_m, orientation_deg)
    orient_factor = orientation_factor_deg(orientation_deg)
    annual_kwh_per_kw_adj = annual_kwh_per_kw * (1.0 - shading_loss) * orient_factor

    if sanctioned_load_kw is None or sanctioned_load_kw <= 0:
        sanctioned_load_kw = 3.0
    if avg_daily_full_load_hours is None or avg_daily_full_load_hours <= 0:
        avg_daily_full_load_hours = 5.0
    annual_load_kwh = sanctioned_load_kw * avg_daily_full_load_hours * 365

    required_kw = annual_load_kwh / (annual_kwh_per_kw_adj + 1e-9)

    roof_area_m2 = sqft_to_m2(roof_area_sqft)
    max_kw_by_area = (roof_area_m2 / AREA_PER_KW_M2) * 0.95

    if currency == "USD":
        cost_per_kw = COST_PER_KW_USD
        tariff = DEFAULT_TARIFF_USD_PER_KWH
    else:
        cost_per_kw = COST_PER_KW_PKR
        tariff = DEFAULT_TARIFF_PKR_PER_KWH

    max_kw_by_budget = None
    if budget and budget > 0:
        max_kw_by_budget = budget / cost_per_kw

    if preferred_system == "Auto":
        candidates = [required_kw, max_kw_by_area]
        if max_kw_by_budget:
            candidates.append(max_kw_by_budget)
        recommended_kw = max(0.0, min([c for c in candidates if c is not None]))
        recommended_kw = max(recommended_kw, 0.5)
    else:
        recommended_kw = required_kw
        if max_kw_by_area:
            recommended_kw = min(recommended_kw, max_kw_by_area)
        if max_kw_by_budget:
            recommended_kw = min(recommended_kw, max_kw_by_budget)
        recommended_kw = max(recommended_kw, 0.5)

    recommended_kw = round(recommended_kw, 2)
    panels_needed = math.ceil((recommended_kw * 1000) / DEFAULT_PANEL_WATT)

    if preferred_system == "24/7":
        backup_hours = 8
    elif preferred_system == "Hybrid":
        backup_hours = 4
    else:
        backup_hours = 0

    battery_kwh_needed = round(max(0.0, sanctioned_load_kw * backup_hours), 2)
    battery_unit_kwh = 5.0
    battery_units = math.ceil(battery_kwh_needed / battery_unit_kwh) if battery_kwh_needed > 0 else 0

    dg_kw = 0
    if preferred_system == "24/7":
        dg_kw = math.ceil(sanctioned_load_kw * 1.2)

    cost_pv = recommended_kw * cost_per_kw
    inverter_cost = recommended_kw * INVERTER_COST_PER_KW
    battery_cost = battery_kwh_needed * BATTERY_COST_PER_KWH_USD if currency == "USD" else battery_kwh_needed * (BATTERY_COST_PER_KWH_USD * 300)
    generator_cost = dg_kw * (GENERATOR_COST_PER_KW_USD if currency == "USD" else GENERATOR_COST_PER_KW_USD * 300)

    hardware_cost = cost_pv + inverter_cost + battery_cost + generator_cost
    bos_cost = BOS_PERCENT * hardware_cost
    total_cost = round(hardware_cost + bos_cost, 2)

    # Monthly generation
    monthly_generation = {}
    for m, val in monthly_irradiance.items():
        month_kwh_per_kw = val * PANEL_EFFICIENCY * AREA_PER_KW_M2
        month_kwh_per_kw_adj = month_kwh_per_kw * (1.0 - shading_loss) * orient_factor
        monthly_generation[m] = round(month_kwh_per_kw_adj * recommended_kw, 1)

    annual_generation_kwh = round(sum(monthly_generation.values()), 1)
    annual_savings = min(annual_generation_kwh, annual_load_kwh) * tariff
    if annual_savings <= 0:
        payback_years = None
    else:
        payback_years = round(total_cost / annual_savings, 1)

    result = {
        "lat": lat,
        "lon": lon,
        "annual_irradiance_kwh_m2": round(annual_irradiance, 1),
        "annual_kwh_per_kw_adj": round(annual_kwh_per_kw_adj, 1),
        "monthly_generation_kwh": monthly_generation,
        "annual_generation_kwh": annual_generation_kwh,
        "annual_load_kwh": round(annual_load_kwh, 1),
        "recommended_kw": recommended_kw,
        "panels_needed": panels_needed,
        "battery_kwh_needed": battery_kwh_needed,
        "battery_units": battery_units,
        "dg_kw": dg_kw,
        "total_cost": total_cost,
        "currency": currency,
        "payback_years": payback_years,
        "shading_loss_pct": round(shading_loss * 100, 1),
        "orientation_factor": round(orient_factor, 2),
        "max_kw_by_area": round(max_kw_by_area, 2),
        "max_kw_by_budget": round(max_kw_by_budget, 2) if max_kw_by_budget else None,
        "cost_breakdown": {
            "pv_cost": round(cost_pv, 2),
            "inverter_cost": round(inverter_cost, 2),
            "battery_cost": round(battery_cost, 2),
            "generator_cost": round(generator_cost, 2),
            "bos_cost": round(bos_cost, 2)
        }
    }
    return result

# ---------- LLM Summarizer ----------
def generate_summary(results_df, monthly_df, cost_df):
    text_prompt = f"""
    Here is the feasibility analysis of a solar system:

    Results:
    {results_df.to_string(index=False)}

    Monthly Generation:
    {monthly_df.to_string(index=False)}

    Cost Breakdown:
    {cost_df.to_string(index=False)}

    Please provide a clear, user-friendly summary with recommendations
    (e.g., is this feasible, what is the payback, should batteries/generators be added).
    """
    try:
        if gemini_model is not None:
            response = gemini_model.generate_content(text_prompt)
            if hasattr(response, "text"):
                return response.text
            elif isinstance(response, dict) and "candidates" in response:
                return str(response)
            else:
                return str(response)
        else:
            raise RuntimeError("Gemini model not initialized")
    except Exception as e:
        # Fallback local summary
        try:
            params = results_df.set_index("Parameter").to_dict()["Value"]
            rec_kw = params.get("Recommended system", "n/a")
            total_cost = params.get("Estimated total cost", "n/a")
            payback = params.get("Payback period (years)", "n/a")
            shading = params.get("Shading loss (%)", "n/a")
            fallback = (
                f"Summary (fallback): Recommended system: {rec_kw}. Estimated total cost: {total_cost}. "
                f"Estimated annual generation: {params.get('Total yearly generation (kWh)', 'n/a')} kWh. "
                f"Shading loss: {shading}. Estimated payback: {payback} years. "
                "Recommendation: Review battery/generator options if you need backup (Hybrid/24/7)."
            )
            return fallback
        except Exception as e2:
            return f"LLM Error: {e}; Fallback failed: {e2}"

# ---------- RAG helpers ----------
def drive_url_to_id(url: str) -> str:
    try:
        parts = url.split('/')
        if "file" in parts:
            for i,p in enumerate(parts):
                if p == "d" and i+1 < len(parts):
                    return parts[i+1]
        if "id=" in url:
            q = url.split("id=")[1]
            q = q.split('&')[0]
            return q
    except Exception:
        pass
    raise ValueError(f"Cannot parse drive id from URL: {url}")

def download_pdf_from_drive(drive_url: str, dest_folder="rag_pdfs") -> str:
    global gdown
    if gdown is None:
        # try import on demand (user may not have installed it)
        try:
            import gdown as _gdown
            gdown = _gdown
        except Exception:
            raise RuntimeError("gdown not installed. Install it in the environment.")
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder, exist_ok=True)
    file_id = drive_url_to_id(drive_url)
    dest_path = os.path.join(dest_folder, f"{file_id}.pdf")
    if os.path.exists(dest_path):
        print("Already downloaded:", dest_path)
        return dest_path
    url = f"https://drive.google.com/uc?id={file_id}"
    print("Downloading", url)
    try:
        gdown.download(url, dest_path, quiet=False)
    except Exception as e:
        try:
            import urllib.request
            urllib.request.urlretrieve(url, dest_path)
        except Exception as e2:
            raise RuntimeError(f"Download failed: {e}; fallback failed: {e2}")
    return dest_path

def extract_text_from_pdf(path: str) -> str:
    global PyPDF2
    if PyPDF2 is None:
        try:
            import PyPDF2 as _PyPDF2
            PyPDF2 = _PyPDF2
        except Exception:
            raise RuntimeError("PyPDF2 not installed. Install it in the environment.")
    text = []
    try:
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for p in reader.pages:
                try:
                    t = p.extract_text()
                    if t:
                        text.append(t)
                except Exception:
                    pass
    except Exception as e:
        print("PDF read error", e)
    return "\n".join(text)

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if start >= L:
            break
    return chunks

def build_rag_index(drive_urls: List[str], model_name="all-MiniLM-L6-v2"):
    """
    Build RAG index (embeddings + FAISS). This is heavy; call only when user requests.
    """
    global RAG_INDEX, RAG_EMBEDDER, RAG_META, RAG_DIM, RAG_INITIALIZED, SentenceTransformer, faiss

    # lazy import if necessary
    missing = []
    if SentenceTransformer is None:
        try:
            from sentence_transformers import SentenceTransformer as _ST
            SentenceTransformer = _ST
        except Exception:
            missing.append("sentence-transformers")
    if faiss is None:
        try:
            import faiss as _faiss
            faiss = _faiss
        except Exception:
            missing.append("faiss")
    # gdown and PyPDF2 handled in their functions
    if missing:
        raise RuntimeError(f"Missing libraries for RAG: {missing}. Install them in the environment.")

    print("Loading embedding model:", model_name)
    RAG_EMBEDDER = SentenceTransformer(model_name)

    all_meta = []
    for url in drive_urls:
        try:
            pdf_path = download_pdf_from_drive(url)
            raw_text = extract_text_from_pdf(pdf_path)
            if not raw_text or len(raw_text.strip()) == 0:
                print("No text extracted from:", pdf_path)
                continue
            chunks = chunk_text(raw_text, chunk_size=1000, overlap=200)
            for i, ch in enumerate(chunks):
                meta = {"source": os.path.basename(pdf_path), "chunk_id": i}
                all_meta.append({"text": ch, **meta})
        except Exception as e:
            print("Error processing URL", url, ":", e)

    if len(all_meta) == 0:
        raise RuntimeError("No text chunks were created from provided PDFs.")

    texts = [m["text"] for m in all_meta]
    print(f"Creating embeddings for {len(texts)} chunks...")
    embeddings = RAG_EMBEDDER.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embeddings.shape[1]
    RAG_DIM = dim
    # Create FAISS index (IndexFlatIP with normalized vectors for cosine sim)
    index = faiss.IndexFlatIP(dim)
    faiss.normalize_L2(embeddings)
    index.add(embeddings.astype('float32'))
    RAG_INDEX = index
    RAG_META = all_meta
    RAG_INITIALIZED = True
    print("RAG index built. dim:", dim, "n_chunks:", len(all_meta))

def rag_retrieve(query: str, top_k: int = 3) -> List[Dict]:
    global RAG_INDEX, RAG_EMBEDDER, RAG_META, RAG_DIM, RAG_INITIALIZED
    if not RAG_INITIALIZED or RAG_INDEX is None or RAG_EMBEDDER is None:
        raise RuntimeError("RAG index not initialized.")
    q_emb = RAG_EMBEDDER.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = RAG_INDEX.search(q_emb, top_k)
    results = []
    ids = I[0]
    for idx in ids:
        if idx < 0 or idx >= len(RAG_META):
            continue
        m = RAG_META[idx]
        results.append(m)
    return results

# ---------- Chatbot fallback based on last results ----------
def _fallback_answer_based_on_last_results(user_message, last_results_local):
    if not last_results_local:
        return "I don't have any computed results yet. Please run the feasibility check first (press 'Check Feasibility')."

    msg = user_message.lower()

    if "payback" in msg or "pay back" in msg:
        py = last_results_local.get("payback_years")
        if py is None:
            return "Based on the available data there isn't a calculable payback (annual savings appear to be zero)."
        return f"Estimated payback period is about {py} years."

    if "recommended" in msg or "size" in msg or "kW" in msg or "kw" in msg:
        return f"Recommended system size is {last_results_local.get('recommended_kw')} kWp ({last_results_local.get('panels_needed')} panels)."

    if "annual" in msg or "year" in msg:
        return f"Estimated annual generation: {last_results_local.get('annual_generation_kwh')} kWh. Estimated annual load: {last_results_local.get('annual_load_kwh')} kWh."

    if "monthly" in msg:
        mg = last_results_local.get("monthly_generation_kwh", {})
        if not mg:
            return "Monthly generation data not available."
        months = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
        for mon in months:
            if mon in msg:
                key = mon[:3].upper()
                return f"{key}: {mg.get(key)} kWh generated in that month (estimated)."
        sorted_months = sorted(mg.items(), key=lambda x: x[1], reverse=True)
        top = sorted_months[:3]
        top_str = ", ".join([f"{m}: {v} kWh" for m, v in top])
        return f"Top months: {top_str}. You can ask for a specific month (e.g., 'May generation')."

    if "cost" in msg or "price" in msg or "total cost" in msg:
        return f"Estimated total cost: {last_results_local.get('currency')} {last_results_local.get('total_cost'):,}. Cost breakdown: {last_results_local.get('cost_breakdown')}."

    if "shading" in msg or "loss" in msg:
        return f"Estimated shading loss is {last_results_local.get('shading_loss_pct')}% and orientation factor is {last_results_local.get('orientation_factor')}."

    rec = last_results_local.get("recommended_kw")
    payback = last_results_local.get("payback_years")
    annual = last_results_local.get("annual_generation_kwh")
    return (
        f"Quick summary: Recommended {rec} kWp system, estimated annual generation {annual} kWh, "
        f"estimated payback {payback} years (if payback is None then annual savings were estimated as zero). "
        "Ask a specific question about payback, monthly generation, costs, or batteries for targeted answers."
    )

# ---------- Chatbot (modified to use RAG when available) ----------
def chatbot_fn(user_message, history):
    global last_results, RAG_INITIALIZED, gemini_model

    if history is None:
        history = []

    retrieved_texts = []
    retrieved_sources = []
    rag_error = None
    try:
        if RAG_INITIALIZED:
            top_chunks = rag_retrieve(user_message, top_k=3)
            for t in top_chunks:
                excerpt = t.get("text", "")
                if len(excerpt) > 1000:
                    excerpt = excerpt[:1000] + "..."
                retrieved_texts.append(excerpt)
                retrieved_sources.append(t.get("source", "unknown"))
    except Exception as e:
        rag_error = str(e)
        retrieved_texts = []
        retrieved_sources = []

    results_context = ""
    if last_results:
        try:
            rec_kw = last_results.get("recommended_kw")
            annual = last_results.get("annual_generation_kwh")
            payback = last_results.get("payback_years")
            total_cost = last_results.get("total_cost")
            shading = last_results.get("shading_loss_pct")
            results_context = (
                f"Latest computed results: recommended_kw={rec_kw} kWp; annual_generation_kwh={annual} kWh; "
                f"payback_years={payback}; total_cost={last_results.get('currency')} {total_cost}; shading_loss_pct={shading}%."
            )
        except Exception:
            results_context = "Latest computed results are available."

    system_instructions = (
        "You are a helpful solar/renewable-energy assistant. Answer the user's question clearly and practically. "
        "If the user asks for numbers or references, state assumptions or mention missing details. "
        f"{results_context}\n"
    )

    context_block = ""
    if retrieved_texts:
        context_block += "Use the following extracted document snippets to answer the question. Provide concise answers and cite the source filenames in square brackets. If the answer is not in the documents, say you couldn't find it and then answer from domain knowledge.\n\n"
        for i, txt in enumerate(retrieved_texts):
            src = retrieved_sources[i] if i < len(retrieved_sources) else f"doc{i}"
            context_block += f"[SOURCE {i+1}: {src}]\n{txt}\n\n"

    if rag_error:
        context_block += f"\n(Note: RAG retrieval had an error: {rag_error})\n"

    prompt = system_instructions + context_block
    try:
        if history:
            last_turns = history[-6:]
            for u, b in last_turns:
                prompt += f"User: {u}\nAssistant: {b}\n"
    except Exception:
        pass

    prompt += f"\nNow answer the user's question. Be concise and practical.\nUser question: {user_message}\n"

    bot_reply = None
    try:
        if gemini_model is not None:
            response = gemini_model.generate_content(prompt)
            if hasattr(response, "text"):
                bot_reply = response.text
            else:
                bot_reply = str(response)
    except Exception as e:
        print("Gemini generation error in RAG chatbot:", e)
        bot_reply = None

    if not bot_reply or bot_reply.strip() == "":
        try:
            if retrieved_texts:
                snippet_summaries = []
                for i, s in enumerate(retrieved_texts):
                    snippet_summaries.append(f"Snippet {i+1} (from {retrieved_sources[i]}): {s[:250].replace(chr(10),' ')}")
                combined = "\n".join(snippet_summaries)
                bot_reply = f"I found the following relevant snippets from the documents:\n{combined}\n\nIf you'd like, I can quote more or search for a different phrase. Otherwise, here's a quick answer based on these documents and domain knowledge:\n\n"
                bot_reply += _fallback_answer_based_on_last_results(user_message, last_results)
            else:
                bot_reply = _fallback_answer_based_on_last_results(user_message, last_results)
        except Exception:
            bot_reply = "Sorry, I couldn't generate an answer. Try re-running the feasibility check or ask a simpler question."

    if isinstance(history, list):
        history = history + [(user_message, bot_reply)]
    else:
        history = [(user_message, bot_reply)]

    return history, history

# ---------- Gradio UI ----------
def run_gradio(
    address, lat, lon,
    house_area_type, house_area_value,
    roof_area_sqft_input,
    roof_height_m,
    front_height_m, back_height_m, left_height_m, right_height_m,
    orientation_deg,
    sanctioned_load_kw,
    avg_daily_full_load_hours,
    budget,
    currency,
    preferred_system
):
    global last_results
    out = compute_system(
        address=address, lat=lat if lat != 0 else None, lon=lon if lon != 0 else None,
        house_area_type=house_area_type, house_area_value=house_area_value,
        roof_area_sqft_input=roof_area_sqft_input,
        roof_height_m=roof_height_m,
        front_height_m=front_height_m, back_height_m=back_height_m,
        left_height_m=left_height_m, right_height_m=right_height_m,
        orientation_deg=orientation_deg,
        sanctioned_load_kw=sanctioned_load_kw,
        avg_daily_full_load_hours=avg_daily_full_load_hours,
        budget=budget,
        currency=currency,
        preferred_system=preferred_system
    )

    last_results = out

    results_dict = {
        "Location": f"{out['lat']}, {out['lon']}",
        "Annual irradiance (kWh/m²/yr)": out['annual_irradiance_kwh_m2'],
        "Recommended system": f"{out['recommended_kw']} kWp ({out['panels_needed']} panels)",
        "Total yearly generation (kWh)": out['annual_generation_kwh'],
        "Roof-limited max capacity (kWp)": out['max_kw_by_area'],
        "Budget-limited max (kWp)": out['max_kw_by_budget'],
        "Shading loss (%)": out['shading_loss_pct'],
        "Orientation factor": out['orientation_factor'],
        "Estimated total cost": f"{out['currency']} {out['total_cost']:,}",
        "Payback period (years)": out['payback_years'],
        "Battery (kWh / units)": f"{out['battery_kwh_needed']} / {out['battery_units']}",
        "Generator size (kW)": out['dg_kw'],
    }

    results_df = pd.DataFrame(list(results_dict.items()), columns=["Parameter", "Value"])
    monthly_df = pd.DataFrame(list(out['monthly_generation_kwh'].items()), columns=["Month", "kWh"])
    cost_df = pd.DataFrame(list(out['cost_breakdown'].items()), columns=["Component", "Amount"])

    summary_text = generate_summary(results_df, monthly_df, cost_df)

    return results_df, monthly_df, cost_df, summary_text

# ---------- Functions to control RAG from UI ----------
def init_rag_button():
    """
    Build the RAG index on demand. This is heavy; call only when you need document retrieval.
    """
    global RAG_INITIALIZED
    if RAG_INITIALIZED:
        return "RAG already initialized."
    try:
        build_rag_index(RAG_DOC_SOURCES, model_name="all-MiniLM-L6-v2")
        return "RAG initialization completed successfully."
    except Exception as e:
        return f"RAG initialization failed: {e}"

def clear_rag_button():
    """
    Clear/free RAG resources. Attempt to call garbage collection.
    """
    global RAG_INDEX, RAG_META, RAG_EMBEDDER, RAG_DIM, RAG_INITIALIZED
    RAG_INDEX = None
    RAG_META = None
    RAG_EMBEDDER = None
    RAG_DIM = None
    RAG_INITIALIZED = False
    gc.collect()
    return "RAG cleared and memory freed (best-effort)."

# Build Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## ☀️ Solar Feasibility Analyzer")
    gr.Markdown("AI-powered tool to assess solar potential, costs, and savings for your property.")

    with gr.Row():
        with gr.Column(scale=1):
            address = gr.Textbox(label="Address", placeholder="e.g., Islamabad, Pakistan")
            lat = gr.Number(label="Latitude (leave 0 to use Address)", value=0)
            lon = gr.Number(label="Longitude (leave 0 to use Address)", value=0)
            house_area_type = gr.Radio(choices=["none", "marla", "sqft"], value="none", label="House area type")
            house_area_value = gr.Number(label="House area value", value=0)
            roof_area_sqft_input = gr.Number(label="Roof area (sq.ft.) — leave 0 to auto-calc", value=0)
            roof_height_m = gr.Number(label="Roof height (m)", value=5)
            front_height_m = gr.Number(label="Front fence height (m)", value=0)
            back_height_m = gr.Number(label="Back wall height (m)", value=0)
            left_height_m = gr.Number(label="Left wall height (m)", value=0)
            right_height_m = gr.Number(label="Right wall height (m)", value=0)
            orientation_deg = gr.Number(label="Roof orientation (deg from N, 180 = south)", value=180)
        with gr.Column(scale=1):
            sanctioned_load_kw = gr.Number(label="Sanctioned Load (kW)", value=3.0)
            avg_daily_full_load_hours = gr.Number(label="Avg daily load hours", value=5.0)
            budget = gr.Number(label="Budget (enter 0 to ignore)", value=0)
            currency = gr.Radio(choices=["USD", "PKR"], value="PKR", label="Currency")
            preferred_system = gr.Radio(choices=["Auto", "On-grid", "Hybrid", "24/7"], value="Auto", label="Preferred system")
            run_btn = gr.Button("Check Feasibility")

    results_table = gr.Dataframe(label="Results", interactive=False)
    monthly_table = gr.Dataframe(label="Monthly Generation (kWh)", interactive=False)
    cost_table = gr.Dataframe(label="Cost Breakdown", interactive=False)
    summary_box = gr.Textbox(label="LLM Summary & Recommendations", interactive=False, lines=10)

    # Hook up the compute button (COMPLETE inputs & outputs)
    run_btn.click(
        run_gradio,
        inputs=[
            address, lat, lon,
            house_area_type, house_area_value, roof_area_sqft_input, roof_height_m,
            front_height_m, back_height_m, left_height_m, right_height_m, orientation_deg,
            sanctioned_load_kw, avg_daily_full_load_hours,
            budget, currency, preferred_system
        ],
        outputs=[results_table, monthly_table, cost_table, summary_box]
    )

    gr.Markdown("## 💬 Ask the Solar Feasibility Chatbot (RAG)")
    chatbot = gr.Chatbot(label="Energy Assistant (RAG)")  # keep original tuple-style history to avoid breaking existing handler
    chat_state = gr.State(value=[])
    msg = gr.Textbox(label="Your Question", placeholder="Ask about solar sizing, payback, batteries, shading, or ask document-specific questions...")
    send = gr.Button("Send")
    clear = gr.Button("Clear Chat")

    # Submit on Enter or Send button
    msg.submit(chatbot_fn, inputs=[msg, chat_state], outputs=[chatbot, chat_state])
    send.click(chatbot_fn, inputs=[msg, chat_state], outputs=[chatbot, chat_state])

    # Clear the chat
    def _clear_chat():
        return [], []
    clear.click(_clear_chat, inputs=None, outputs=[chatbot, chat_state])

    # RAG control buttons & status
    with gr.Row():
        init_rag_btn = gr.Button("Build Document Index (RAG)")
        clear_rag_btn = gr.Button("Clear RAG Index")
        rag_status = gr.Textbox(label="RAG Status / Messages", interactive=False, lines=2)

    init_rag_btn.click(init_rag_button, inputs=None, outputs=rag_status)
    clear_rag_btn.click(clear_rag_button, inputs=None, outputs=rag_status)

# Note: RAG initialization is NOT run automatically at startup anymore.
# This prevents the Spaces container from exceeding memory limits on launch.

# Launch app (Hugging Face-compatible)
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
