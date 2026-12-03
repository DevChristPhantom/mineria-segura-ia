"""Registro de incidentes de EPP en SQLite (persistente entre sesiones)."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DB = RAIZ / "data" / "eventos.db"
CAPTURAS = RAIZ / "data" / "capturas"

_SQL = """
CREATE TABLE IF NOT EXISTS eventos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha TEXT NOT NULL,
    fuente TEXT,
    zona TEXT,
    trabajador TEXT,
    tipo TEXT NOT NULL,       -- falta_epp | zona_restringida | caida
    detalle TEXT,
    confianza REAL,
    captura TEXT,
    estado TEXT DEFAULT 'abierto'   -- abierto | revisado | falso_positivo
)
"""


def _con():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute(_SQL)
    return con


def turno(dt: datetime) -> str:
    return "Día (07-19)" if 7 <= dt.hour < 19 else "Noche (19-07)"


def registrar(fuente: str, zona: str, trabajador: str, tipo: str, detalle: str,
              confianza: float, recorte_bgr=None, fecha: datetime | None = None) -> int:
    fecha = fecha or datetime.now()
    ruta = None
    if recorte_bgr is not None and recorte_bgr.size:
        CAPTURAS.mkdir(parents=True, exist_ok=True)
        ruta = CAPTURAS / f"{fecha:%Y%m%d_%H%M%S_%f}_{tipo}.jpg"
        cv2.imwrite(str(ruta), recorte_bgr)
    with _con() as con:
        cur = con.execute(
            "INSERT INTO eventos (fecha, fuente, zona, trabajador, tipo, detalle, confianza, captura)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (fecha.isoformat(timespec="seconds"), fuente, zona, trabajador, tipo, detalle,
             round(confianza, 3), str(ruta) if ruta else None),
        )
        return cur.lastrowid


def registrar_resultado(res, fuente: str, zona: str, img_bgr, fecha=None, ya_reportados=None) -> int:
    """Guarda los incumplimientos de un ResultadoFrame. `ya_reportados` (set)
    evita duplicar el mismo trabajador+falta en un video con tracking."""
    n = 0
    alto, ancho = img_bgr.shape[:2]
    for i, t in enumerate(res.trabajadores):
        quien = f"#{t.track_id}" if t.track_id is not None else f"P{i + 1}"
        problemas = [("falta_epp", f) for f in sorted(t.faltantes)]
        if t.en_zona_restringida:
            problemas.append(("zona_restringida", "persona en zona restringida"))
        for tipo, det in problemas:
            clave = (fuente, quien, tipo, det)
            if ya_reportados is not None:
                if t.track_id is not None and clave in ya_reportados:
                    continue
                ya_reportados.add(clave)
            x1, y1, x2, y2 = (int(max(0, t.box[0])), int(max(0, t.box[1])),
                              int(min(ancho, t.box[2])), int(min(alto, t.box[3])))
            registrar(fuente, zona, quien, tipo, det, t.conf, img_bgr[y1:y2, x1:x2], fecha)
            n += 1
    if res.caidas:
        registrar(fuente, zona, "-", "caida", f"{res.caidas} posible(s) caída(s)", 0.0, img_bgr, fecha)
        n += 1
    return n


def cargar() -> pd.DataFrame:
    with _con() as con:
        df = pd.read_sql_query("SELECT * FROM eventos ORDER BY fecha DESC", con)
    if not df.empty:
        df["fecha"] = pd.to_datetime(df["fecha"])
        df["turno"] = df["fecha"].apply(turno)
    return df


def cambiar_estado(evento_id: int, estado: str) -> None:
    with _con() as con:
        con.execute("UPDATE eventos SET estado=? WHERE id=?", (estado, evento_id))


def borrar_todo() -> None:
    with _con() as con:
        con.execute("DELETE FROM eventos")
