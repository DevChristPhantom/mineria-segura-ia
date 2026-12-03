"""Punto de entrada: navegación con iconos Material Symbols (estilo redondeado)."""
import streamlit as st

st.set_page_config(page_title="Minería Segura IA", page_icon=":material/health_and_safety:", layout="wide")

paginas = {
    "": [
        st.Page("inicio.py", title="Inicio", icon=":material/home:", default=True),
    ],
    "Herramientas": [
        st.Page("pages/1_Deteccion_EPP.py", title="Detección de EPP", icon=":material/engineering:"),
        st.Page("pages/2_Asistente_Normativo.py", title="Asistente normativo", icon=":material/menu_book:"),
        st.Page("pages/3_Dashboard.py", title="Dashboard", icon=":material/monitoring:"),
    ],
}

st.navigation(paginas).run()
