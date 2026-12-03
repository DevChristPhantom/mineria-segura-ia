import tempfile
import time
from datetime import datetime, timedelta

import cv2
import numpy as np
import streamlit as st

from comun import AZUL, RAIZ, ROJO, VERDE, buscador, configurar, encabezado, kpi, selector_modelo
from src import eventos
from src.epp.detector import EPP_ITEMS, ZONAS_TRABAJO, analizar_frame
from src.rag.asistente import normas_para_falta

configurar()
encabezado("engineering", "Detección de EPP y zonas restringidas",
           "Detecta a cada trabajador, revisa su EPP según la zona de trabajo y registra los incumplimientos.",
           "orange")

# --- Configuración -----------------------------------------------------------
with st.sidebar:
    st.header(":material/tune: Configuración")
    modelo = selector_modelo()
    zona = st.selectbox("Zona de trabajo", list(ZONAS_TRABAJO))
    requeridos = st.multiselect("EPP obligatorio", list(EPP_ITEMS), default=ZONAS_TRABAJO[zona],
                                format_func=EPP_ITEMS.get)
    conf = st.slider("Confianza mínima", 0.10, 0.90, 0.35, 0.05)
    imgsz = st.select_slider("Resolución de análisis", [480, 640, 896], value=640,
                             help="Más alta detecta mejor objetos pequeños, pero es más lenta en CPU.")
    st.divider()
    usar_zona = st.toggle("Zona restringida", help="Área donde nadie debe estar (p. ej. radio de giro de una pala).")
    zonas_norm = None
    if usar_zona:
        x = st.slider("Horizontal (%)", 0, 100, (55, 100))
        y = st.slider("Vertical (%)", 0, 100, (40, 100))
        x1, x2, y1, y2 = x[0] / 100, x[1] / 100, y[0] / 100, y[1] / 100
        zonas_norm = [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
    guardar = st.toggle("Guardar incidentes en el registro", value=True)

st.session_state["ultima_zona"] = zona

ESTADOS = {
    "CUMPLE": (":material/check_circle:", "green"),
    "REVISAR": (":material/help:", "orange"),
    "INCUMPLE": (":material/cancel:", "red"),
}


def leer_imagen(archivo) -> np.ndarray:
    datos = np.frombuffer(archivo.getvalue(), np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


def mostrar_resultado(res, img, fuente):
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Trabajadores", res.total)
    kpi(c2, "Cumplen", res.cumplen, VERDE)
    kpi(c3, "Incumplen", res.incumplen, ROJO)
    pct = f"{100 * res.cumplen / res.total:.0f}%" if res.total else "—"
    kpi(c4, "Cumplimiento", pct, AZUL)
    st.write("")

    izq, der = st.columns([3, 2])
    izq.image(cv2.cvtColor(res.imagen_anotada, cv2.COLOR_BGR2RGB), use_container_width=True)
    with der:
        st.subheader("Detalle por trabajador")
        if not res.trabajadores:
            st.info("No se detectaron trabajadores.")
        for i, t in enumerate(res.trabajadores, 1):
            icono, color = ESTADOS[t.estado]
            with st.expander(f"Trabajador {i} · :{color}[{t.estado.capitalize()}]", icon=icono,
                             expanded=t.estado == "INCUMPLE"):
                if t.presentes:
                    st.markdown("**Lleva:** " + ", ".join(EPP_ITEMS.get(p, p) for p in sorted(t.presentes)))
                if t.faltantes:
                    st.markdown("**Le falta:** " + ", ".join(EPP_ITEMS.get(p, p) for p in sorted(t.faltantes)))
                if t.no_verificados:
                    st.markdown("**No verificado** (no visible en la imagen): "
                                + ", ".join(EPP_ITEMS.get(p, p) for p in sorted(t.no_verificados)))
                if t.en_zona_restringida:
                    st.markdown(":red[:material/block: **Dentro de zona restringida**]")
        if res.caidas:
            st.error(f"Posible caída detectada ({res.caidas}). Verificar de inmediato.", icon=":material/personal_injury:")

    # Vincular con la norma
    faltas = sorted({f for t in res.trabajadores for f in t.faltantes}
                    | ({"zona_restringida"} if any(t.en_zona_restringida for t in res.trabajadores) else set())
                    | ({"caida"} if res.caidas else set()))
    if faltas:
        b = buscador()
        st.subheader(":blue[:material/gavel:] ¿Qué dice la norma?")
        if b is None:
            st.info("Construye el índice de normas en la página *Asistente normativo* para ver los artículos.")
        else:
            for falta in faltas:
                nombre = EPP_ITEMS.get(falta, falta.replace("_", " ").capitalize())
                with st.expander(f"Incumplimiento: {nombre}", icon=":material/description:"):
                    for f in normas_para_falta(b, falta):
                        st.markdown(f'<div class="cita"><b>{f.cita}</b><br>{f.texto[:600]}…</div>',
                                    unsafe_allow_html=True)
                    if st.button("Preguntar al asistente", key=f"preg_{falta}_{fuente}", icon=":material/forum:"):
                        st.session_state["pregunta_pendiente"] = (
                            f"¿Qué obligaciones establece la norma sobre {nombre.lower()} y qué debe hacer "
                            f"el supervisor si un trabajador no lo usa?")
                        st.switch_page("pages/2_Asistente_Normativo.py")

    # Streamlit re-ejecuta la página en cada clic: guardar cada imagen una sola vez.
    guardados = st.session_state.setdefault("guardados", set())
    clave = (fuente, img.shape, int(img[::8, ::8].sum()), zona, tuple(requeridos), str(zonas_norm))
    if guardar and faltas and clave not in guardados:
        guardados.add(clave)
        n = eventos.registrar_resultado(res, fuente, zona, img)
        st.toast(f"{n} incidente(s) guardados en el registro")


tab_img, tab_cam, tab_vid = st.tabs([":material/photo_library: Imágenes", ":material/photo_camera: Cámara", ":material/videocam: Video"])

with tab_img:
    archivos = st.file_uploader("Sube una o varias fotos de frente de trabajo", type=["jpg", "jpeg", "png"],
                                accept_multiple_files=True)
    ejemplos = sorted((RAIZ / "data" / "samples").glob("*.jpg"))
    if not archivos and ejemplos:
        ej = st.selectbox("…o prueba con una imagen de ejemplo", [None] + ejemplos,
                          format_func=lambda p: "—" if p is None else p.name)
        if ej is not None:
            img = cv2.imread(str(ej))
            t0 = time.perf_counter()
            res = analizar_frame(modelo, img, requeridos, conf, zonas_norm, imgsz=imgsz)
            st.caption(f"Analizado en {time.perf_counter() - t0:.2f} s")
            mostrar_resultado(res, img, ej.name)
    for a in archivos or []:
        st.markdown(f"#### {a.name}")
        img = leer_imagen(a)
        t0 = time.perf_counter()
        res = analizar_frame(modelo, img, requeridos, conf, zonas_norm, imgsz=imgsz)
        st.caption(f"Analizado en {time.perf_counter() - t0:.2f} s")
        mostrar_resultado(res, img, a.name)
        st.divider()

with tab_cam:
    foto = None
    if st.toggle(":material/photo_camera: Activar cámara", help="El navegador te pedirá permiso para usar la cámara."):
        foto = st.camera_input("Toma una foto con la cámara")
    if foto:
        img = leer_imagen(foto)
        res = analizar_frame(modelo, img, requeridos, conf, zonas_norm, imgsz=imgsz)
        mostrar_resultado(res, img, f"camara_{datetime.now():%H%M%S}")

with tab_vid:
    st.markdown("Analiza un video de cámara de seguridad. Cada trabajador recibe un **ID de seguimiento**, "
                "así un mismo incumplimiento se registra una sola vez.")
    video = st.file_uploader("Video (mp4, avi, mov)", type=["mp4", "avi", "mov", "mkv"])
    paso = st.slider("Analizar 1 de cada N frames", 1, 30, 5, help="Más alto = más rápido en CPU.")
    if video and st.button("Analizar video", type="primary", icon=":material/play_arrow:"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video.getvalue())
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        salida = RAIZ / "data" / "capturas" / f"video_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        salida.parent.mkdir(parents=True, exist_ok=True)
        escritor = None
        barra = st.progress(0.0, "Procesando…")
        cuadro = st.empty()
        resumen = st.empty()
        ya = set()
        inicio = datetime.now()
        n_frame = n_inc = 0
        cumpl = []
        primero = True
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n_frame % paso == 0:
                res = analizar_frame(modelo, frame, requeridos, conf, zonas_norm, tracking=True,
                                     imgsz=imgsz, primer_frame=primero)
                primero = False
                if res.total:
                    cumpl.append(res.cumplen / res.total)
                if guardar:
                    momento = inicio + timedelta(seconds=n_frame / fps)
                    n_inc += eventos.registrar_resultado(res, video.name, zona, frame, momento, ya)
                if escritor is None:
                    h, w = res.imagen_anotada.shape[:2]
                    escritor = cv2.VideoWriter(str(salida), cv2.VideoWriter_fourcc(*"mp4v"), fps / paso, (w, h))
                escritor.write(res.imagen_anotada)
                cuadro.image(cv2.cvtColor(res.imagen_anotada, cv2.COLOR_BGR2RGB), use_container_width=True)
                resumen.markdown(f"Frame {n_frame}/{total} · incidentes nuevos: **{n_inc}** · "
                                 f"cumplimiento promedio: **{100 * np.mean(cumpl):.0f}%**" if cumpl else
                                 f"Frame {n_frame}/{total}")
            n_frame += 1
            barra.progress(min(1.0, n_frame / total), f"Procesando… {n_frame}/{total}")
        cap.release()
        if escritor is not None:
            escritor.release()
            barra.progress(1.0, "Listo")
            st.success(f"Video analizado: {n_inc} incidente(s) únicos registrados.")
            st.download_button("Descargar video anotado", salida.read_bytes(), file_name=salida.name,
                               icon=":material/download:")
