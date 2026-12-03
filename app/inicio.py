import json

import streamlit as st

from comun import AZUL, NARANJA, RAIZ, ROJO, configurar, encabezado, kpi
from src import eventos

configurar()
encabezado("health_and_safety", "Minería Segura IA",
           "Visión artificial y asistente normativo para la seguridad en operaciones mineras. Detecta faltas de "
           "EPP en fotos, cámara o video, las registra y las vincula con el artículo del reglamento que se incumple.")

df = eventos.cargar()
indice = RAIZ / "data" / "indice" / "fragmentos.json"
n_frag = len(json.loads(indice.read_text(encoding="utf-8"))) if indice.exists() else "—"
c1, c2, c3 = st.columns(3)
kpi(c1, "Incidentes registrados", len(df), ROJO)
kpi(c2, "Abiertos", int((df["estado"] == "abierto").sum()) if not df.empty else 0, NARANJA)
kpi(c3, "Fragmentos de normas indexados", n_frag, AZUL)
st.write("")

MODULOS = [
    ("engineering", "orange", "Detección de EPP", "pages/1_Deteccion_EPP.py",
     ["Cumplimiento **por trabajador** según la zona", "Zonas restringidas",
      "Video con seguimiento de cada persona", "Alerta de posible caída"]),
    ("menu_book", "blue", "Asistente normativo", "pages/2_Asistente_Normativo.py",
     ["Búsqueda híbrida (palabras + semántica)", "Respuestas con **cita del artículo**",
      "Checklists y quiz de capacitación", "Funciona sin internet en modo extractivo"]),
    ("monitoring", "violet", "Dashboard", "pages/3_Dashboard.py",
     ["Incidentes por tipo, turno, hora y zona", "Revisión y falsos positivos", "Exportación a CSV"]),
]

for col, (icono, color, titulo, pagina, puntos) in zip(st.columns(3), MODULOS):
    with col.container(border=True):
        st.subheader(f":{color}[:material/{icono}:] {titulo}")
        st.markdown("\n".join(f"- {p}" for p in puntos))
        st.page_link(pagina, label="Abrir", icon=":material/arrow_forward:")

st.divider()
st.caption(":material/info: Proyecto académico / de portafolio. Las detecciones sirven para alertar y deben "
           "revisarse por una persona; no reemplazan la supervisión ni el texto oficial de las normas.")
