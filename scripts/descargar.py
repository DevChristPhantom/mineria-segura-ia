"""Descarga los modelos YOLO y las normas en PDF, y construye el índice.

Uso:  python scripts/descargar.py
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

ARCHIVOS = {
    # Modelos de visión
    "models/construction_ppe.pt":
        "https://huggingface.co/killuminati1/construction-ppe-yolov8/resolve/main/best.pt",
    "models/safetyvision_v2.pt":
        "https://huggingface.co/ayushgupta7777/safetyvision-yolov8/resolve/main/v2/best.pt",
    "models/base/yolo11n.pt":
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    # Normas (fuentes oficiales o espejos de FAO/MINEM)
    "data/normas/ds_024-2016-em.pdf": "https://faolex.fao.org/docs/pdf/per160277.pdf",
    "data/normas/ds_023-2017-em.pdf": "https://faolex.fao.org/docs/pdf/per173452.pdf",
    "data/normas/ds_034-2023-em.pdf":
        "https://cdn.www.gob.pe/uploads/document/file/5634713/4990975-ds-n-034-2023-em.PDF",
    "data/normas/ley_29783.pdf": "https://www.ugel02.gob.pe/sites/default/files/PRCCSST/ley29783.pdf",
}


def main() -> None:
    for destino, url in ARCHIVOS.items():
        ruta = RAIZ / destino
        if ruta.exists():
            print(f"✓ {destino}")
            continue
        ruta.parent.mkdir(parents=True, exist_ok=True)
        print(f"↓ {destino}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            ruta.write_bytes(r.read())

    # Imágenes de ejemplo: vienen dentro del paquete ultralytics
    import shutil
    import ultralytics
    muestras = RAIZ / "data" / "samples"
    muestras.mkdir(parents=True, exist_ok=True)
    for img in (Path(ultralytics.__file__).parent / "assets").glob("*.jpg"):
        if not (muestras / img.name).exists():
            shutil.copy(img, muestras / img.name)

    from src.rag.indice import construir, Buscador
    if not Buscador.existe():
        construir()
    print("Listo. Ejecuta:  streamlit run app/app.py")


if __name__ == "__main__":
    main()
