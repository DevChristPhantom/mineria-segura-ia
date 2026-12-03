# ⛏️ Minería Segura IA

Plataforma de **visión artificial** y **asistente normativo con IA** para la seguridad en operaciones mineras del Perú.

- Detecta si cada trabajador lleva el EPP que exige su zona de trabajo (en fotos, cámara o video).
- Registra los incumplimientos.
- Los vincula con el artículo del **Reglamento de Seguridad y Salud Ocupacional en Minería (DS 024-2016-EM)** que se está incumpliendo.

> Proyecto académico y de portafolio. Las detecciones son alertas para que una persona las revise. No reemplazan la supervisión ni el texto oficial de las normas.

![Detección de EPP: cada trabajador con su estado y el EPP que le falta](docs/img/deteccion_epp.jpg)

## Módulos

| Módulo | Qué hace |
|---|---|
| 🦺 **Detección de EPP** | Pipeline de dos etapas: un YOLO11 (COCO) detecta a las **personas** y un YOLOv8 especializado detecta el **EPP** y las faltas de EPP (casco, chaleco, lentes, guantes, respirador, arnés, botas, protección auditiva). Cada EPP se asigna a su trabajador y se evalúa contra el EPP obligatorio de la zona (tajo, planta, taller, altura). Incluye zonas restringidas, alerta de posible caída y **seguimiento con ByteTrack** en video, para registrar un mismo incumplimiento una sola vez. |
| 📚 **Asistente normativo (RAG)** | Indexa el DS 024-2016-EM, sus modificatorias (DS 023-2017-EM y DS 034-2023-EM), la Ley 29783 y su reglamento (DS 005-2012-TR) **artículo por artículo**. Busca de forma híbrida (BM25 + embeddings multilingües, unidos con Reciprocal Rank Fusion). **Claude** redacta la respuesta citando `[Norma, Art. N]`. Tiene modos de checklist de inspección, quiz de capacitación y explicación para trabajadores nuevos. Sin API key funciona en **modo extractivo**. |
| 📊 **Dashboard** | KPIs de incidentes por tipo, turno, hora y zona. Permite revisar cada incidente (marcarlo como revisado o falso positivo) y exportar a CSV. Los datos se guardan en SQLite. |

**La integración entre módulos** es lo que diferencia el proyecto: cuando se detecta una falta de EPP, la app muestra los artículos de la norma relacionados. Con un clic, el asistente explica qué obligaciones hay y qué debe hacer el supervisor.

## Capturas

| Asistente normativo (modo offline, con citas) | Dashboard de incidentes |
|---|---|
| ![Asistente normativo respondiendo con artículos del DS 024-2016-EM](docs/img/asistente.jpg) | ![Dashboard con KPIs y gráficos de incidentes](docs/img/dashboard.jpg) |

## Arquitectura

```
Imagen / cámara / video
   │
   ├─► YOLO11n (personas, ByteTrack) ─┐
   └─► YOLOv8 EPP (19 clases) ────────┴─► Asignación EPP→trabajador ─► Reglas por zona ─► Incidentes (SQLite)
                                                                                    │
PDF de normas ─► Partición por artículo ─► BM25 + embeddings ─► RRF ◄───────────────┘
                                                              │
                                                              └─► Claude (respuesta con citas) / modo extractivo
```

## Instalación (Windows, CPU)

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python scripts\descargar.py      # modelos, normas e índice
.\.venv\Scripts\streamlit run app\app.py      # desde la raíz del proyecto (usa .streamlit/config.toml)
```

Para activar las respuestas redactadas por Claude (opcional):

```powershell
$env:ANTHROPIC_API_KEY = "tu-clave"
```

## Estructura

```
app/            Interfaz Streamlit (app.py = navegación, inicio + 3 páginas)
src/epp/        Detección, asignación EPP→persona, zonas, dibujo
src/rag/        Indexación de normas, búsqueda híbrida, asistente con Claude
src/eventos.py  Registro de incidentes (SQLite)
scripts/        Descarga de modelos y normas
notebooks/      Reentrenamiento del modelo de EPP en Google Colab (GPU gratis)
```

## Modelos y datos

| Recurso | Fuente | Licencia |
|---|---|---|
| Detector de EPP (recomendado) | [killuminati1/construction-ppe-yolov8](https://huggingface.co/killuminati1/construction-ppe-yolov8) | Apache-2.0 |
| Detector de EPP alternativo | [ayushgupta7777/safetyvision-yolov8](https://huggingface.co/ayushgupta7777/safetyvision-yolov8) | AGPL-3.0 |
| Detector de personas | [Ultralytics YOLO11n](https://github.com/ultralytics/assets) | AGPL-3.0 |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` | Apache-2.0 |
| Imágenes de ejemplo | Se copian desde el paquete `ultralytics` al ejecutar `scripts/descargar.py` | AGPL-3.0 |
| Normas | El Peruano, vía FAOLEX, MINEM (gob.pe) y UGEL 02 | Dominio público |

Ultralytics se distribuye bajo AGPL-3.0. Si publicas o despliegas este proyecto, respeta esa licencia.

## Limitaciones conocidas

- Los modelos de EPP se entrenaron con imágenes de **construcción**, no de mina. Pueden fallar con poca luz, polvo o equipos mineros. En `notebooks/` hay un notebook para reentrenar con imágenes propias.
- Que un EPP no se vea no prueba que falte: por eso existe el estado **REVISAR**, aparte de **INCUMPLE**.
- La extracción de artículos depende del formato del PDF. Revisa siempre el texto oficial vigente.

## Próximos pasos

- Reentrenar con un dataset de mina (fajas, palas, camiones, interior mina).
- Conectar cámaras RTSP en tiempo real y enviar alertas por WhatsApp o correo.
- Detectar la proximidad entre personas y equipos pesados.

## Licencia

[AGPL-3.0](LICENSE), la misma licencia de Ultralytics, de la que depende el proyecto.
