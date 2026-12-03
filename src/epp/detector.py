"""Detección de EPP con YOLO y evaluación de cumplimiento por trabajador.

El modelo YOLO detecta objetos sueltos (casco, chaleco, "sin casco", persona...).
Este módulo agrega la lógica que hace falta en una mina:
  1. Asocia cada EPP / falta de EPP a la persona que lo lleva.
  2. Evalúa a cada persona contra el EPP obligatorio de la zona de trabajo.
  3. Detecta personas dentro de zonas restringidas (polígonos).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# --- Normalización de clases -------------------------------------------------
# Distintos modelos públicos nombran las clases de forma diferente. Se llevan
# todas a un vocabulario común en español.
EPP_ITEMS = {
    "casco": "Casco",
    "chaleco": "Chaleco reflectivo",
    "lentes": "Lentes de seguridad",
    "guantes": "Guantes",
    "mascarilla": "Respirador / mascarilla",
    "arnes": "Arnés",
    "botas": "Botas de seguridad",
    "orejeras": "Protección auditiva",
}

_ALIASES = {
    "casco": ["hardhat", "hard_hat", "helmet", "hard-hat"],
    "chaleco": ["safety vest", "safety_vest", "vest"],
    "lentes": ["goggles", "glass", "glasses"],
    "guantes": ["gloves", "glove"],
    "mascarilla": ["mask"],
    "arnes": ["harness"],
    "botas": ["boots", "boot"],
    "orejeras": ["ear-protection", "ear_protection", "ear protection"],
}


def normalizar_clase(nombre: str) -> tuple[str, bool] | None:
    """Devuelve (item_epp | 'persona' | 'caida', es_falta) o None si no interesa."""
    n = nombre.strip().lower()
    if n in ("person", "worker", "persona"):
        return ("persona", False)
    if "fall" in n and "detect" in n:
        return ("caida", False)
    falta = n.startswith("no-") or n.startswith("no_") or n.startswith("no ")
    base = n[3:] if falta else n
    for item, alias in _ALIASES.items():
        if base in alias:
            return (item, falta)
    return None


# --- Zonas de trabajo ----------------------------------------------------------
ZONAS_TRABAJO = {
    "Tajo abierto / mina": ["casco", "chaleco", "lentes"],
    "Planta concentradora": ["casco", "chaleco", "lentes", "guantes", "mascarilla"],
    "Taller de mantenimiento": ["casco", "lentes", "guantes"],
    "Trabajo en altura": ["casco", "chaleco", "arnes"],
    "Solo casco y chaleco": ["casco", "chaleco"],
}


@dataclass
class Deteccion:
    clase: str          # nombre normalizado
    falta: bool         # True si es "NO-xxx"
    conf: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 en píxeles
    track_id: int | None = None


@dataclass
class Trabajador:
    box: tuple[float, float, float, float]
    conf: float
    track_id: int | None = None
    presentes: set[str] = field(default_factory=set)
    faltantes: set[str] = field(default_factory=set)   # vistos como "NO-xxx"
    no_verificados: set[str] = field(default_factory=set)
    en_zona_restringida: bool = False

    @property
    def cumple(self) -> bool:
        return not self.faltantes and not self.en_zona_restringida

    @property
    def estado(self) -> str:
        if self.faltantes or self.en_zona_restringida:
            return "INCUMPLE"
        if self.no_verificados:
            return "REVISAR"
        return "CUMPLE"


@dataclass
class ResultadoFrame:
    trabajadores: list[Trabajador]
    detecciones: list[Deteccion]
    caidas: int
    imagen_anotada: np.ndarray

    @property
    def total(self) -> int:
        return len(self.trabajadores)

    @property
    def cumplen(self) -> int:
        return sum(1 for t in self.trabajadores if t.estado == "CUMPLE")

    @property
    def incumplen(self) -> int:
        return sum(1 for t in self.trabajadores if t.estado == "INCUMPLE")


# --- Modelo ------------------------------------------------------------------
@lru_cache(maxsize=4)
def cargar_modelo(ruta: str):
    from ultralytics import YOLO

    return YOLO(ruta)


def modelos_disponibles(carpeta: Path) -> list[Path]:
    return sorted(carpeta.glob("*.pt"))


# --- Geometría ----------------------------------------------------------------
def _fraccion_dentro(inner, outer) -> float:
    """Fracción del área de `inner` que cae dentro de `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _punto_en_poligono(pt, poligono_px) -> bool:
    if len(poligono_px) < 3:
        return False
    cnt = np.array(poligono_px, dtype=np.int32)
    return cv2.pointPolygonTest(cnt, (float(pt[0]), float(pt[1])), False) >= 0


def _caja_persona_virtual(det: Deteccion, alto_img: int) -> tuple:
    """Si el modelo no detectó a la persona, se estima su silueta a partir de
    un EPP (p. ej. un casco en la cabeza implica un cuerpo debajo)."""
    x1, y1, x2, y2 = det.box
    w, h = x2 - x1, y2 - y1
    if det.clase in ("casco", "lentes", "mascarilla", "orejeras"):
        return (x1 - w, y1, x2 + w, min(alto_img, y2 + h * 6))
    return (x1 - w * 0.3, y1 - h * 0.8, x2 + w * 0.3, y2 + h * 1.5)


# --- Evaluación ---------------------------------------------------------------
def evaluar(
    detecciones: list[Deteccion],
    requeridos: list[str],
    alto_img: int,
    zonas_restringidas_px: list[list[tuple[int, int]]] | None = None,
    crear_virtuales: bool = True,
) -> list[Trabajador]:
    """`crear_virtuales`: si un EPP no cae sobre ninguna persona detectada, se
    asume una persona alrededor. Útil solo si no hay detector de personas."""
    personas = [d for d in detecciones if d.clase == "persona"]
    epps = [d for d in detecciones if d.clase not in ("persona", "caida")]

    trabajadores = [Trabajador(box=p.box, conf=p.conf, track_id=p.track_id) for p in personas]

    for e in epps:
        # Asignar a la persona que más contiene al EPP.
        mejor, mejor_f = None, 0.0
        for t in trabajadores:
            f = _fraccion_dentro(e.box, t.box)
            if f > mejor_f:
                mejor, mejor_f = t, f
        if mejor is None or mejor_f < 0.4:
            if not crear_virtuales:
                continue  # EPP suelto (en una mesa, colgado...): se ignora
            # Persona no detectada: crear un trabajador virtual alrededor del EPP,
            # salvo que ya exista uno virtual que lo contenga.
            mejor = Trabajador(box=_caja_persona_virtual(e, alto_img), conf=e.conf)
            trabajadores.append(mejor)
        if e.falta:
            mejor.faltantes.add(e.clase)
        else:
            mejor.presentes.add(e.clase)

    trabajadores = _fusionar_virtuales(trabajadores)

    for t in trabajadores:
        # Si se vio el EPP puesto, gana sobre una detección "NO-xxx" dudosa.
        t.faltantes -= t.presentes
        t.faltantes &= set(requeridos)
        t.no_verificados = set(requeridos) - t.presentes - t.faltantes
        if zonas_restringidas_px:
            pie = ((t.box[0] + t.box[2]) / 2, t.box[3])
            t.en_zona_restringida = any(_punto_en_poligono(pie, z) for z in zonas_restringidas_px)
    return trabajadores


def _fusionar_virtuales(trabajadores: list[Trabajador]) -> list[Trabajador]:
    """Une trabajadores virtuales que se solapan mucho (mismo cuerpo)."""
    out: list[Trabajador] = []
    for t in trabajadores:
        for o in out:
            if _fraccion_dentro(t.box, o.box) > 0.6 or _fraccion_dentro(o.box, t.box) > 0.6:
                o.presentes |= t.presentes
                o.faltantes |= t.faltantes
                if t.track_id is not None and o.track_id is None:
                    o.track_id = t.track_id
                break
        else:
            out.append(t)
    return out


# --- Dibujo -------------------------------------------------------------------
COLORES = {"CUMPLE": (46, 160, 67), "REVISAR": (0, 165, 255), "INCUMPLE": (40, 40, 220)}


def dibujar(img: np.ndarray, trabajadores, detecciones, zonas_px=None, mostrar_epp=True) -> np.ndarray:
    out = img.copy()
    if zonas_px:
        capa = out.copy()
        for z in zonas_px:
            if len(z) >= 3:
                cv2.fillPoly(capa, [np.array(z, np.int32)], (0, 0, 200))
        out = cv2.addWeighted(capa, 0.25, out, 0.75, 0)
        for z in zonas_px:
            if len(z) >= 3:
                cv2.polylines(out, [np.array(z, np.int32)], True, (0, 0, 255), 2)

    esc = max(0.5, min(out.shape[:2]) / 900)
    if mostrar_epp:
        for d in detecciones:
            if d.clase == "persona":
                continue
            x1, y1, x2, y2 = map(int, d.box)
            col = (60, 60, 230) if d.falta or d.clase == "caida" else (200, 160, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)

    for t in trabajadores:
        x1, y1, x2, y2 = map(int, t.box)
        col = COLORES[t.estado]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, max(2, int(3 * esc)))
        tag = t.estado
        if t.track_id is not None:
            tag = f"#{t.track_id} {tag}"
        if t.faltantes:
            tag += " sin " + ",".join(sorted(t.faltantes))
        if t.en_zona_restringida:
            tag += " ZONA RESTRINGIDA"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * esc, 1)
        y_txt = max(th + 4, y1)
        cv2.rectangle(out, (x1, y_txt - th - 6), (x1 + tw + 6, y_txt), col, -1)
        cv2.putText(out, tag, (x1 + 3, y_txt - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * esc,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


# --- API principal ------------------------------------------------------------
def _a_detecciones(res, conf_min: float) -> list[Deteccion]:
    nombres = res.names
    dets: list[Deteccion] = []
    if res.boxes is None:
        return dets
    ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [None] * len(res.boxes)
    for xyxy, c, k, tid in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(),
                               res.boxes.cls.int().tolist(), ids):
        if c < conf_min:
            continue
        norm = normalizar_clase(nombres[k])
        if norm is None:
            continue
        dets.append(Deteccion(clase=norm[0], falta=norm[1], conf=float(c), box=tuple(xyxy), track_id=tid))
    return dets


def zonas_a_pixeles(zonas_norm, ancho, alto):
    return [[(int(x * ancho), int(y * alto)) for x, y in z] for z in (zonas_norm or [])]


RUTA_PERSONAS = Path(__file__).resolve().parents[2] / "models" / "base" / "yolo11n.pt"


def detectar_personas(img_bgr, conf: float, tracking: bool, primer_frame: bool, imgsz: int) -> list[Deteccion]:
    """Etapa 1: un YOLO general (COCO) encuentra a las personas, con más
    robustez que los modelos de EPP. Clase 0 de COCO = persona."""
    modelo = cargar_modelo(str(RUTA_PERSONAS))
    args = dict(conf=conf, imgsz=imgsz, classes=[0], verbose=False)
    if tracking:
        res = modelo.track(img_bgr, persist=not primer_frame, tracker="bytetrack.yaml", **args)[0]
    else:
        res = modelo.predict(img_bgr, **args)[0]
    if res.boxes is None:
        return []
    ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [None] * len(res.boxes)
    return [Deteccion("persona", False, float(c), tuple(b), tid)
            for b, c, tid in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), ids)]


def analizar_frame(
    modelo,
    img_bgr: np.ndarray,
    requeridos: list[str],
    conf: float = 0.35,
    zonas_norm=None,
    tracking: bool = False,
    imgsz: int = 640,
    primer_frame: bool = False,
    dos_etapas: bool = True,
) -> ResultadoFrame:
    """Analiza una imagen.
    - `dos_etapas`: usa un detector de personas aparte (recomendado).
    - `tracking=True` sigue a cada trabajador entre frames (video); pasar
      `primer_frame=True` en el primer frame de cada video para reiniciar el tracker."""
    alto, ancho = img_bgr.shape[:2]
    usar_personas = dos_etapas and RUTA_PERSONAS.exists()
    if tracking and not usar_personas:
        res = modelo.track(img_bgr, persist=not primer_frame, conf=min(conf, 0.25), imgsz=imgsz,
                           tracker="bytetrack.yaml", verbose=False)[0]
    else:
        res = modelo.predict(img_bgr, conf=min(conf, 0.25), imgsz=imgsz, verbose=False)[0]
    dets = _a_detecciones(res, conf)
    if usar_personas:
        dets = [d for d in dets if d.clase != "persona"]
        dets += detectar_personas(img_bgr, max(0.3, conf), tracking, primer_frame, imgsz)
    zonas_px = zonas_a_pixeles(zonas_norm, ancho, alto)
    trabajadores = evaluar(dets, requeridos, alto, zonas_px, crear_virtuales=not usar_personas)
    caidas = sum(1 for d in dets if d.clase == "caida")
    anotada = dibujar(img_bgr, trabajadores, dets, zonas_px)
    return ResultadoFrame(trabajadores, dets, caidas, anotada)
