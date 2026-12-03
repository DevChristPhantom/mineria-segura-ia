from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from comun import AZUL, MORADO, NARANJA, ROJO, configurar, encabezado, kpi
from src import eventos
from src.epp.detector import EPP_ITEMS

configurar()
encabezado("monitoring", "Dashboard de incidentes de seguridad", color="violet")

df = eventos.cargar()
if df.empty:
    st.info("Todavía no hay incidentes registrados. Analiza imágenes o videos en *Detección de EPP*.",
            icon=":material/inbox:")
    st.stop()

ETIQUETA = {**{k: f"Sin {v.lower()}" for k, v in EPP_ITEMS.items()},
            "persona en zona restringida": "Zona restringida"}
df["incidente"] = df.apply(
    lambda r: "Posible caída" if r.tipo == "caida" else ETIQUETA.get(r.detalle, r.detalle), axis=1)
df["dia"] = df["fecha"].dt.date
df["hora"] = df["fecha"].dt.hour

with st.sidebar:
    st.header(":material/filter_list: Filtros")
    dmin, dmax = df["dia"].min(), df["dia"].max()
    rango = st.date_input("Fechas", (dmin, dmax), min_value=dmin, max_value=dmax)
    zonas = st.multiselect("Zona", sorted(df["zona"].dropna().unique()))
    estados = st.multiselect("Estado", ["abierto", "revisado", "falso_positivo"], default=["abierto", "revisado"])

f = df.copy()
if isinstance(rango, tuple) and len(rango) == 2:
    f = f[(f["dia"] >= rango[0]) & (f["dia"] <= rango[1])]
if zonas:
    f = f[f["zona"].isin(zonas)]
if estados:
    f = f[f["estado"].isin(estados)]

c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Incidentes", len(f), ROJO)
kpi(c2, "Abiertos", int((f["estado"] == "abierto").sum()), NARANJA)
top = f["incidente"].mode()
kpi(c3, "Falta más común", top.iloc[0] if not top.empty else "—", MORADO)
kpi(c4, "Fuentes analizadas", f["fuente"].nunique(), AZUL)
st.write("")

g1, g2 = st.columns(2)
por_tipo = f["incidente"].value_counts().reset_index()
por_tipo.columns = ["incidente", "cantidad"]
g1.plotly_chart(px.bar(por_tipo, x="cantidad", y="incidente", orientation="h", title="Incidentes por tipo",
                       color_discrete_sequence=["#dc2626"]).update_layout(yaxis_title=None),
                use_container_width=True)
por_turno = f.groupby(["turno", "incidente"]).size().reset_index(name="cantidad")
g2.plotly_chart(px.bar(por_turno, x="turno", y="cantidad", color="incidente", title="Incidentes por turno"),
                use_container_width=True)

g3, g4 = st.columns(2)
por_hora = f.groupby("hora").size().reindex(range(24), fill_value=0).reset_index(name="cantidad")
g3.plotly_chart(px.area(por_hora, x="hora", y="cantidad", title="Distribución por hora del día",
                        color_discrete_sequence=["#f59e0b"]), use_container_width=True)
por_zona = f.groupby(["zona", "incidente"]).size().reset_index(name="cantidad")
g4.plotly_chart(px.treemap(por_zona, path=["zona", "incidente"], values="cantidad",
                           title="Incidentes por zona"), use_container_width=True)

st.subheader(":material/table_rows: Registro de incidentes")
tabla = f[["id", "fecha", "zona", "fuente", "trabajador", "incidente", "confianza", "estado"]]
st.dataframe(tabla, use_container_width=True, hide_index=True)

col_a, col_b = st.columns([2, 1])
with col_a:
    st.markdown("**Revisar incidente**")
    sel = st.selectbox("Incidente", f["id"].tolist(),
                       format_func=lambda i: f"#{i} · " + " · ".join(
                           str(x) for x in f.loc[f.id == i, ["fecha", "incidente", "fuente"]].iloc[0]))
    fila = f[f.id == sel].iloc[0]
    if fila["captura"] and Path(fila["captura"]).exists():
        st.image(fila["captura"], width=260)
    b1, b2 = st.columns(2)
    if b1.button("Marcar revisado", icon=":material/task_alt:"):
        eventos.cambiar_estado(int(sel), "revisado")
        st.rerun()
    if b2.button("Falso positivo", icon=":material/do_not_disturb_on:"):
        eventos.cambiar_estado(int(sel), "falso_positivo")
        st.rerun()
with col_b:
    st.markdown("**Exportar**")
    st.download_button("CSV", tabla.to_csv(index=False).encode("utf-8-sig"), "incidentes.csv", "text/csv",
                       icon=":material/download:")
    with st.popover("Borrar registro", icon=":material/delete:"):
        st.warning("Se borrarán todos los incidentes.")
        if st.button("Confirmar borrado", type="primary", icon=":material/delete_forever:"):
            eventos.borrar_todo()
            st.rerun()
