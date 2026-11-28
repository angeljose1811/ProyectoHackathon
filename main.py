import os
import math
import time
import uuid
from typing import List, Optional
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import numpy as np
from openai import OpenAI
from fastapi.middleware.cors import CORSMiddleware

import utils.transport
import utils.session
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuración del cliente LLM (Puedes usar OpenAI, Groq o Gemini)
# Si no pones API KEY, el sistema funcionará en "Modo Simulación Local" para que nunca falle en el Demo Day.
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if API_KEY else None

# --- MODELOS DE DATOS ---
class MemoryNode(BaseModel):
    id: str
    content: str
    importance: float          # Relevancia inicial (0.2 a 1.0)
    stability: float           # Resistencia al olvido (aumenta con cada refuerzo)
    access_count: int          # Veces que se ha recordado/reforzado
    created_at_hours: float    # Timestamp simulado en horas
    last_accessed_hours: float # Última vez que se usó
    retention: float = 1.0     # Fuerza actual (0.0 a 1.0)
    status: str = "ACTIVE"     # ACTIVE, COMPRESSED, FORGOTTEN

class ChatRequest(BaseModel):
    message: str
    top_k: int = 3

class TimeAdvanceRequest(BaseModel):
    hours: float

# --- ESTADO EN MEMORIA ---
class SynapseMemoryEngine:
    def __init__(self):
        self.memories: List[MemoryNode] = []
        self.virtual_clock_hours: float = 0.0
        self.FORGET_THRESHOLD = 0.25   # Debajo de esto, el agente "olvida" el detalle
        self.COMPRESS_THRESHOLD = 0.50 # Debajo de esto, pasa a memoria comprimida

    def _compute_importance(self, text: str) -> float:
        """Heurística rápida (o LLM) para puntuar importancia intrínseca."""
        high_priority_keywords = [
            "alergia", "alérgico", "nombre", "soy", "vivo", "presupuesto",
            "objetivo", "proyecto", "importante", "nunca", "siempre", "clave", "meta"
        ]
        score = 0.45
        lower = text.lower()
        for kw in high_priority_keywords:
            if kw in lower:
                score += 0.20
        return min(1.0, round(score, 2))

    def _similarity(self, text_a: str, text_b: str) -> float:
        """Similitud léxica + solapamiento semántico ligero (cero latencia, 100% determinista)."""
        stop = {"el", "la", "los", "las", "un", "una", "de", "del", "que", "y", "en", "a", "por", "para", "con", "mi", "me", "es", "hoy"}
        words_a = set(w.strip(".,?!¡¿") for w in text_a.lower().split()) - stop
        words_b = set(w.strip(".,?!¡¿") for w in text_b.lower().split()) - stop
        if not words_a or not words_b:
            return 0.0
        intersection = len(words_a & words_b)
        union = len(words_a | words_b)
        return intersection / union

    def recalculate_all(self):
        """Aplica la Curva de Olvido de Ebbinghaus: R = e^(-Δt / S)"""
        for mem in self.memories:
            delta_t = max(0.0, self.virtual_clock_hours - mem.last_accessed_hours)
            # La estabilidad S depende de la importancia inicial y cuántas veces se ha reforzado
            effective_stability = mem.stability * (1.0 + 0.6 * mem.access_count)
            raw_retention = math.exp(-delta_t / effective_stability)
            # Factor combinado con importancia base
            mem.retention = round(min(1.0, raw_retention * (0.6 + 0.4 * mem.importance)), 3)

            if mem.retention < self.FORGET_THRESHOLD:
                mem.status = "FORGOTTEN"
            elif mem.retention < self.COMPRESS_THRESHOLD:
                mem.status = "COMPRESSED"
            else:
                mem.status = "ACTIVE"

    def add_memory(self, content: str) -> MemoryNode:
        importance = self._compute_importance(content)
        # Estabilidad inicial en horas (ej. un dato trivial dura ~12h, uno crítico ~72h)
        base_stability = 12.0 + (importance * 60.0)
        node = MemoryNode(
            id=str(uuid.uuid4())[:6],
            content=content,
            importance=importance,
            stability=round(base_stability, 1),
            access_count=1,
            created_at_hours=self.virtual_clock_hours,
            last_accessed_hours=self.virtual_clock_hours,
            retention=1.0,
            status="ACTIVE"
        )
        self.memories.append(node)
        self.recalculate_all()
        return node

    def retrieve_and_reinforce(self, query: str, top_k: int = 3):
        """Recupera los recuerdos más fuertes/relevantes y REFUERZA su sinapsis."""
        self.recalculate_all()
        candidates = []

        for mem in self.memories:
            if mem.status == "FORGOTTEN":
                continue
            sim = self._similarity(query, mem.content)
            # Score híbrido: Relevancia semántica * Fuerza sináptica actual
            activation_score = (sim * 0.65) + (mem.retention * 0.35)
            if sim > 0.05 or mem.importance >= 0.8:
                candidates.append((activation_score, sim, mem))

        candidates.sort(key=lambda x: x[0], reverse=True)
        selected = [c[2] for c in candidates[:top_k]]

        # Efecto de consolidación sináptica: recordar fortalece la memoria
        for mem in selected:
            mem.access_count += 1
            mem.last_accessed_hours = self.virtual_clock_hours

        self.recalculate_all()
        return selected

    def get_token_metrics(self, selected: List[MemoryNode]):
        """Calcula el ahorro real de tokens frente a un enfoque tradicional (volcar todo)."""
        full_tokens = sum(max(1, len(m.content) // 4) for m in self.memories)
        injected_tokens = sum(max(1, len(m.content) // 4) for m in selected)
        saved_pct = round(((full_tokens - injected_tokens) / full_tokens * 100), 1) if full_tokens > 0 else 0.0
        return {
            "traditional_tokens": full_tokens,
            "synapse_tokens": injected_tokens,
            "saved_percent": saved_pct,
            "active_count": sum(1 for m in self.memories if m.status == "ACTIVE"),
            "forgotten_count": sum(1 for m in self.memories if m.status == "FORGOTTEN"),
        }

engine = SynapseMemoryEngine()

# --- ENDPOINTS ---
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/api/state")
def get_state():
    engine.recalculate_all()
    metrics = engine.get_token_metrics([m for m in engine.memories if m.status == "ACTIVE"])
    return {
        "virtual_hours": engine.virtual_clock_hours,
        "memories": engine.memories,
        "metrics": metrics
    }

@app.post("/api/advance_time")
def advance_time(req: TimeAdvanceRequest):
    engine.virtual_clock_hours += req.hours
    engine.recalculate_all()
    return get_state()

@app.post("/api/seed_stress_test")
def seed_stress_test():
    """Carga un historial realista con ruido diario + datos críticos para el Demo Day."""
    engine.memories.clear()
    engine.virtual_clock_hours = 0.0

    sample_events = [
        ("Hoy desayuné pan tostado con café y estaba lloviendo.", 0),
        ("Mi nombre es Ángel, estudio Ingeniería de Sistemas en Cartagena.", 1),
        ("El bus se demoró 15 minutos en llegar a la universidad.", 4),
        ("Dato clave: Soy severamente alérgico a los mariscos y al maní.", 6),
        ("Vi un meme muy bueno sobre programación en C++ esta tarde.", 12),
        ("Mi objetivo principal este mes es ganar el Agent Memory Hackathon.", 18),
        ("Ayer cené pasta con pollo y vi un episodio de una serie.", 24),
        ("Prefiero respuestas técnicas directas, sin rodeos y con código limpio.", 30),
    ]
    for text, hr in sample_events:
        engine.virtual_clock_hours = float(hr)
        engine.add_memory(text)

    engine.virtual_clock_hours = 36.0
    engine.recalculate_all()
    return get_state()

@app.post("/api/chat")
def chat(req: ChatRequest):
    start_time = time.time()
    # 1. Recuperar memoria relevante y reforzar sinapsis
    retrieved = engine.retrieve_and_reinforce(req.message, top_k=req.top_k)
    metrics = engine.get_token_metrics(retrieved)

    # 2. Construir contexto comprimido para el agente
    context_block = "\n".join([f"- [Fuerza:{m.retention}] {m.content}" for m in retrieved]) or "Sin recuerdos activos relevantes."

    if client:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": f"Eres un asistente con memoria biológica. Usa SOLO estos recuerdos activos si son relevantes:\n{context_block}"},
                {"role": "user", "content": req.message}
            ],
            temperature=0.3
        )
        reply = completion.choices[0].message.content
    else:
        # Respuesta inteligente determinista si no hay API Key configurada
        if retrieved:
            facts = " | ".join([m.content for m in retrieved])
            reply = f"Basado en mi memoria activa consolidada ({len(retrieved)} nodos recuperados): {facts}."
        else:
            reply = "No tengo recuerdos activos sobre eso (los datos triviales antiguos ya fueron olvidados para ahorrar contexto)."

    # 3. Guardar el nuevo mensaje del usuario como recuerdo
    engine.add_memory(req.message)
    latency_ms = round((time.time() - start_time) * 1000, 1)

    return {
        "reply": reply,
        "retrieved_ids": [m.id for m in retrieved],
        "latency_ms": latency_ms,
        "state": get_state(),
        "turn_metrics": metrics
    }