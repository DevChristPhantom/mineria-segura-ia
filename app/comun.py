"""Utilidades compartidas por las páginas de Streamlit."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src.epp.detector import cargar_modelo, modelos_disponibles  # noqa: E402
from src.rag.indice import Buscador  # noqa: E402

CARPETA_MODELOS = RAIZ / "models"

NOMBRES_MODELO = {
    "safetyvision_v2.pt": "SafetyVision v2 (13 clases, YOLOv8s)",
    "construction_ppe.pt": "SafeSight Construction (19 clases) · recomendado",
}

# Colores del sistema de Apple (Human Interface Guidelines)
VERDE, ROJO, NARANJA, AZUL, MORADO = "#34C759", "#FF3B30", "#FF9500", "#007AFF", "#AF52DE"

CSS = """
<style>
h1, h2, h3 {letter-spacing: -0.02em;}
.block-container {padding-top: 2.2rem;}
.kpi {border-radius: 14px; padding: 14px 16px; background: var(--secondary-background-color);
      border: 1px solid rgba(128,128,128,.14); box-shadow: 0 1px 2px rgba(0,0,0,.04);}
.kpi .t {margin: 0 0 6px; font-size: .78rem; font-weight: 500; opacity: .7; display: flex;
         align-items: center; gap: 7px;}
.kpi .t i {width: 8px; height: 8px; border-radius: 50%; flex: none;}
.kpi p {margin: 0; font-size: 1.65rem; font-weight: 650; letter-spacing: -0.02em;}
.cita {font-size: .85rem; padding: 10px 12px; border-radius: 10px;
       background: var(--secondary-background-color); margin-bottom: 8px;}
[data-testid="stExpander"] details {border-radius: 12px;}
.stButton button, .stDownloadButton button {border-radius: 10px;}
</style>
"""


def configurar():
    """Estilos comunes. El título y el icono de cada página los pone st.navigation."""
    st.markdown(CSS, unsafe_allow_html=True)


def encabezado(icono: str, titulo: str, subtitulo: str = "", color: str = "blue"):
    """Título con un icono de Material Symbols (estilo redondeado, similar a SF Symbols)."""
    st.title(f":{color}[:material/{icono}:] {titulo}")
    if subtitulo:
        st.caption(subtitulo)


def kpi(col, titulo: str, valor, color: str = NARANJA):
    # los valores de texto largos van en letra más chica para no romper la tarjeta
    estilo = ' style="font-size:1.05rem;line-height:1.3"' if isinstance(valor, str) and len(valor) > 6 else ""
    col.markdown(f'<div class="kpi"><div class="t"><i style="background:{color}"></i>{titulo}</div><p{estilo}>{valor}</p></div>',
                 unsafe_allow_html=True)


def selector_modelo(key: str = "modelo"):
    pts = modelos_disponibles(CARPETA_MODELOS)
    if not pts:
        st.error("No hay modelos .pt en la carpeta models/. Ejecuta `python scripts/descargar.py`.")
        st.stop()
    # el modelo recomendado primero
    pts.sort(key=lambda p: (p.name != "construction_ppe.pt", p.name))
    elegido = st.selectbox("Modelo de detección", pts, key=key,
                           format_func=lambda p: NOMBRES_MODELO.get(p.name, p.name))
    return cargar_modelo(str(elegido))


@st.cache_resource(show_spinner="Cargando índice de normas…")
def buscador() -> Buscador | None:
    if not Buscador.existe():
        return None
    return Buscador()
