"""Índice de normas de seguridad minera: un fragmento por artículo, con
búsqueda híbrida (BM25 por palabras + embeddings semánticos) unida por RRF."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
CARPETA_NORMAS = RAIZ / "data" / "normas"
CARPETA_INDICE = RAIZ / "data" / "indice"
MODELO_EMB = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# archivo -> lista de secciones {sigla, nombre, inicio?, fin?}
CATALOGO = CARPETA_NORMAS / "catalogo.json"

RE_ARTICULO = re.compile(
    r"(?:^|\n)\s*(?P<cita>[“\"«]\s*)?Art[íi]culo\s+(\d+[A-Za-z]?(?:-[A-Z])?)\s*[°º.]?\s*[.:\-–—]+\s*",
    re.IGNORECASE,
)
MAX_CHARS = 2200


@dataclass
class Fragmento:
    id: int
    norma: str        # sigla, p. ej. "DS 024-2016-EM"
    nombre: str       # nombre completo
    articulo: str     # "97" o "Anexo"
    parte: int        # si el artículo se partió
    texto: str
    pagina: int
    modifica: str = ""  # si es un artículo de otra norma reescrito por esta

    @property
    def cita(self) -> str:
        art = f"Art. {self.articulo}" if self.articulo[0].isdigit() else self.articulo
        if self.modifica:
            return f"{self.modifica}, {art} (texto según {self.norma})"
        return f"{self.norma}, {art}"


def _limpiar(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)  # ligadura "ﬁ" -> "fi"
    t = t.replace("­", "").replace("\r", "")
    # PDFs de El Peruano: la ligadura "fi" sale como "¿ " o "fi " partida
    t = re.sub(r"¿\s?(?=[a-záéíóúñ])", "fi", t)
    t = re.sub(r"À\s?(?=[a-záéíóúñ])", "fl", t)   # "reÀ ectantes" -> "reflectantes"
    t = re.sub(r"(?<=[a-záéíóúñ])fi (?=[a-záéíóúñ])", "fi", t)
    t = re.sub(r"(?<=\s)fi (?=[a-záéíóúñ]{2})", "fi", t)
    t = re.sub(r"-\n(?=[a-záéíóúñ])", "", t)          # palabras cortadas
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _sin_tildes(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def tokenizar(t: str) -> list[str]:
    t = _sin_tildes(t.lower())
    return [w for w in re.findall(r"[a-z0-9]+", t) if len(w) > 2 or w.isdigit()]


def _partir(texto: str) -> list[str]:
    if len(texto) <= MAX_CHARS:
        return [texto]
    partes, actual = [], ""
    for parrafo in re.split(r"\n(?=\s*(?:[a-z]\)|\d+\.|\n))", texto):
        if len(actual) + len(parrafo) > MAX_CHARS and actual:
            partes.append(actual.strip())
            actual = ""
        actual += parrafo + "\n"
    if actual.strip():
        partes.append(actual.strip())
    # cortes duros si algún párrafo es enorme
    out = []
    for p in partes:
        out.extend(p[i:i + MAX_CHARS] for i in range(0, len(p), MAX_CHARS))
    return out


def _leer_pdf(pdf: Path) -> tuple[str, list[int]]:
    from pypdf import PdfReader

    paginas = [_limpiar(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    offsets, completo = [], ""
    for p in paginas:
        offsets.append(len(completo))
        completo += p + "\n"
    return completo, offsets


def extraer_articulos(pdf: Path, norma: str, nombre: str, desde_id: int,
                      inicio: str | None = None, fin: str | None = None,
                      modifica: str = "") -> list[Fragmento]:
    """Parte el texto de la norma en artículos. `inicio`/`fin` son regex que
    delimitan la sección (un mismo PDF puede traer varias normas)."""
    completo, offsets = _leer_pdf(pdf)
    a, b = 0, len(completo)
    if inicio:
        m = re.search(inicio, completo, re.IGNORECASE)
        if m:
            a = m.end()
    if fin:
        m = re.search(fin, completo[a:], re.IGNORECASE)
        if m:
            b = a + m.start()

    def pagina_de(pos):
        return max(i for i, o in enumerate(offsets) if o <= pos) + 1

    frags: list[Fragmento] = []
    marcas = [m for m in RE_ARTICULO.finditer(completo, a, b)]
    vistos: set[str] = set()
    for k, m in enumerate(marcas):
        num = m.group(2)
        mod = modifica if (modifica and m.group("cita")) else ""
        hasta = marcas[k + 1].start() if k + 1 < len(marcas) else b
        cuerpo = completo[m.end():hasta].strip()
        if len(cuerpo) < 25:
            continue
        clave = (num, mod)
        art = num if clave not in vistos else f"{num} (bis)"
        vistos.add(clave)
        for j, parte in enumerate(_partir(cuerpo)):
            frags.append(Fragmento(desde_id + len(frags), norma, nombre, art, j,
                                   f"Artículo {num}.- {parte}" if j == 0 else parte,
                                   pagina_de(m.start()), mod))
    if not marcas:
        for j, parte in enumerate(_partir(completo[a:b])):
            frags.append(Fragmento(desde_id + len(frags), norma, nombre, "Texto", j, parte, 1))
    return frags


# --- Construcción -------------------------------------------------------------
def construir(progreso=print) -> int:
    from rank_bm25 import BM25Okapi  # noqa: F401  (comprobar dependencia)
    from sentence_transformers import SentenceTransformer

    catalogo = json.loads(CATALOGO.read_text(encoding="utf-8"))
    frags: list[Fragmento] = []
    for archivo, secciones in catalogo.items():
        ruta = CARPETA_NORMAS / archivo
        if not ruta.exists():
            progreso(f"Falta {archivo}, se omite")
            continue
        for meta in secciones:
            nuevos = extraer_articulos(ruta, meta["sigla"], meta["nombre"], len(frags),
                                       meta.get("inicio"), meta.get("fin"), meta.get("modifica", ""))
            progreso(f"{meta['sigla']}: {len(nuevos)} fragmentos")
            frags.extend(nuevos)

    progreso("Calculando embeddings (la primera vez descarga el modelo, ~470 MB)...")
    modelo = SentenceTransformer(MODELO_EMB)
    emb = modelo.encode([f.texto for f in frags], batch_size=32, show_progress_bar=False,
                        normalize_embeddings=True)
    CARPETA_INDICE.mkdir(parents=True, exist_ok=True)
    np.save(CARPETA_INDICE / "embeddings.npy", emb.astype(np.float32))
    (CARPETA_INDICE / "fragmentos.json").write_text(
        json.dumps([asdict(f) for f in frags], ensure_ascii=False), encoding="utf-8")
    progreso(f"Índice listo: {len(frags)} fragmentos")
    return len(frags)


# --- Búsqueda -----------------------------------------------------------------
class Buscador:
    def __init__(self):
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        datos = json.loads((CARPETA_INDICE / "fragmentos.json").read_text(encoding="utf-8"))
        self.frags = [Fragmento(**d) for d in datos]
        self.emb = np.load(CARPETA_INDICE / "embeddings.npy")
        self.bm25 = BM25Okapi([tokenizar(f.texto) for f in self.frags])
        self.modelo = SentenceTransformer(MODELO_EMB)
        self.normas = sorted({f.norma for f in self.frags})

    @staticmethod
    def existe() -> bool:
        return (CARPETA_INDICE / "fragmentos.json").exists()

    def buscar(self, consulta: str, k: int = 6, normas: list[str] | None = None) -> list[tuple[Fragmento, float]]:
        mascara = np.array([normas is None or f.norma in normas for f in self.frags])
        # 1) búsqueda léxica
        lex = np.array(self.bm25.get_scores(tokenizar(consulta)))
        # cita directa: "artículo 97"
        m = re.search(r"art[íi]culo\s+(\d+)", consulta, re.IGNORECASE)
        if m:
            lex += np.array([5.0 if f.articulo == m.group(1) else 0.0 for f in self.frags])
        # 2) búsqueda semántica
        q = self.modelo.encode([consulta], normalize_embeddings=True)[0]
        sem = self.emb @ q
        lex[~mascara] = -1e9
        sem[~mascara] = -1e9
        # 3) Reciprocal Rank Fusion
        rrf = np.zeros(len(self.frags))
        for puntajes in (lex, sem):
            orden = np.argsort(-puntajes)[:50]
            for r, i in enumerate(orden):
                rrf[i] += 1.0 / (60 + r)
        mejores = np.argsort(-rrf)[:k]
        return [(self.frags[i], float(rrf[i])) for i in mejores if mascara[i]]

    def articulo(self, norma: str, articulo: str) -> list[Fragmento]:
        return [f for f in self.frags if f.norma == norma and f.articulo == articulo]
