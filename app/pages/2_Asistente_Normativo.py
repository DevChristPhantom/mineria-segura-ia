import streamlit as st

from comun import buscador, configurar, encabezado
from src.rag import indice
from src.rag.asistente import MODOS, hay_credenciales, respuesta_extractiva, responder_stream

configurar()
encabezado("menu_book", "Asistente de normativa de seguridad minera",
           "Pregunta sobre el Reglamento de Seguridad y Salud Ocupacional en Minería y normas relacionadas. "
           "Cada respuesta cita el artículo de donde sale.")

b = buscador()
if b is None:
    st.warning("Aún no existe el índice de normas.")
    if st.button("Construir índice ahora", type="primary", icon=":material/build:"):
        with st.status("Construyendo índice…", expanded=True) as s:
            indice.construir(progreso=st.write)
            s.update(label="Índice construido", state="complete")
        st.cache_resource.clear()
        st.rerun()
    st.stop()

con_llm = hay_credenciales()
with st.sidebar:
    st.header(":material/tune: Opciones")
    normas = st.multiselect("Buscar en", b.normas, default=b.normas)
    modo = st.radio("Tipo de respuesta", list(MODOS))
    k = st.slider("Artículos a consultar", 3, 12, 6)
    if con_llm:
        esfuerzo = st.select_slider("Profundidad de razonamiento", ["low", "medium", "high"], value="low")
        st.success("Claude conectado", icon=":material/cloud_done:")
    else:
        esfuerzo = "low"
        st.info(icon=":material/cloud_off:", body="Modo sin conexión: se muestran los artículos encontrados. "
                "Define ANTHROPIC_API_KEY para respuestas redactadas por Claude.")
    if st.button("Nueva conversación", icon=":material/add_comment:"):
        st.session_state.chat = []
        st.rerun()
    st.caption(f"{len(b.frags)} fragmentos indexados")

st.session_state.setdefault("chat", [])
AVATAR = {"user": ":material/person:", "assistant": ":material/menu_book:"}

SUGERENCIAS = [
    "¿Qué EPP es obligatorio en una operación minera?",
    "¿Cuáles son las obligaciones del supervisor?",
    "¿Qué es el IPERC y cuándo se elabora?",
    "¿Qué requisitos tiene un trabajo en altura?",
    "¿Cada cuánto se reúne el Comité de Seguridad?",
]
if not st.session_state.chat:
    st.markdown(":material/lightbulb: **Prueba con:**")
    cols = st.columns(len(SUGERENCIAS))
    for c, s in zip(cols, SUGERENCIAS):
        if c.button(s, use_container_width=True):
            st.session_state["pregunta_pendiente"] = s

for m in st.session_state.chat:
    with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
        st.markdown(m["content"])
        for cita in m.get("citas", []):
            st.caption(cita)

pregunta = st.chat_input("Escribe tu pregunta…") or st.session_state.pop("pregunta_pendiente", None)
if pregunta:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(pregunta)
    resultados = b.buscar(pregunta, k=k, normas=normas or None)
    frags = [f for f, _ in resultados]
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        if con_llm:
            historial = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
            texto = st.write_stream(responder_stream(pregunta, frags, historial, modo, esfuerzo))
        else:
            texto = respuesta_extractiva(pregunta, frags)
            st.markdown(texto)
        citas = [f.cita for f in frags]
        with st.expander(f"Fuentes consultadas ({len(frags)})", icon=":material/description:"):
            for f in frags:
                st.markdown(f'<div class="cita"><b>{f.cita}</b> · pág. {f.pagina}<br>{f.texto}</div>',
                            unsafe_allow_html=True)
    st.session_state.chat.append({"role": "user", "content": pregunta})
    st.session_state.chat.append({"role": "assistant", "content": texto, "citas": ["Fuentes: " + "; ".join(citas)]})
