"""Asistente normativo: recupera artículos y redacta la respuesta con Claude.
Sin credenciales de Anthropic funciona en modo extractivo (solo artículos)."""
from __future__ import annotations

import os
from typing import Iterator

from .indice import Buscador, Fragmento

MODELO = "claude-opus-5-5"

SISTEMA = """Eres un asistente de seguridad y salud ocupacional en minería peruana.
Respondes SOLO con base en los artículos de normas que se te entregan en <contexto>.

Reglas:
- Cita cada afirmación con la norma y el artículo entre corchetes, p. ej. [DS 024-2016-EM, Art. 97].
- Algunos artículos del DS 024-2016-EM fueron reescritos por el DS 023-2017-EM y el DS 034-2023-EM
  (aparecen como "texto según DS ..."). Si tienes ambas versiones de un artículo, usa la más reciente y dilo.
- Si el contexto no alcanza para responder, dilo claramente y sugiere qué buscar; no inventes artículos ni números.
- Responde en español, claro y práctico, pensando en un supervisor o trabajador de mina.
- Usa listas cuando enumeres obligaciones. Sé breve: máximo unas 250 palabras salvo que pidan detalle.
- Recuerda al final, en una línea, que la respuesta no reemplaza la revisión del texto oficial vigente."""

MODOS = {
    "Pregunta libre": "{q}",
    "Checklist de inspección": (
        "Con base en el contexto, arma un checklist de inspección de campo (casillas ☐) sobre: {q}. "
        "Agrupa por tema y cita el artículo en cada ítem."),
    "Quiz de capacitación": (
        "Con base en el contexto, crea un quiz de 5 preguntas de opción múltiple (A-D) sobre: {q}. "
        "Al final da las respuestas correctas con el artículo que las sustenta."),
    "Explicar a un trabajador nuevo": (
        "Explica en lenguaje sencillo, como en una charla de 5 minutos, qué dice la norma sobre: {q}. "
        "Incluye 3 ejemplos concretos de mina."),
}


def hay_credenciales() -> bool:
    """El SDK resuelve la clave por variable de entorno o por un perfil de
    `ant auth login` (~/.config/anthropic). Basta con que exista alguno."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    if os.environ.get("ANTHROPIC_PROFILE"):
        return True
    from pathlib import Path
    return any((Path.home() / ".config" / "anthropic").glob("**/*.json"))


def _contexto(frags: list[Fragmento]) -> str:
    partes = [f'<articulo cita="{f.cita}" norma="{f.nombre}">\n{f.texto}\n</articulo>' for f in frags]
    return "<contexto>\n" + "\n".join(partes) + "\n</contexto>"


def responder_stream(pregunta: str, frags: list[Fragmento], historial: list[dict] | None = None,
                     modo: str = "Pregunta libre", esfuerzo: str = "low") -> Iterator[str]:
    """Genera la respuesta de Claude por partes (streaming)."""
    import anthropic

    cliente = anthropic.Anthropic()
    mensajes = list(historial or [])[-6:]
    mensajes.append({
        "role": "user",
        "content": f"{_contexto(frags)}\n\n{MODOS.get(modo, '{q}').format(q=pregunta)}",
    })
    try:
        with cliente.beta.messages.stream(
            model=MODELO,
            max_tokens=8000,
            system=SISTEMA,
            messages=mensajes,
            output_config={"effort": esfuerzo},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            for texto in stream.text_stream:
                yield texto
            final = stream.get_final_message()
            if final.stop_reason == "refusal":
                yield "\n\n_(El modelo declinó responder esta consulta.)_"
            elif final.stop_reason == "max_tokens":
                yield "\n\n_(Respuesta cortada por longitud.)_"
    except anthropic.AuthenticationError:
        yield ":orange[:material/warning:] Credencial de Anthropic inválida. Revisa ANTHROPIC_API_KEY."
    except anthropic.RateLimitError:
        yield ":orange[:material/warning:] Límite de uso alcanzado. Intenta en un minuto."
    except anthropic.APIStatusError as e:
        yield f":orange[:material/warning:] Error de la API ({e.status_code}): {e.message}"
    except anthropic.APIConnectionError:
        yield ":orange[:material/warning:] Sin conexión con la API. Se muestran abajo los artículos encontrados."


def respuesta_extractiva(pregunta: str, frags: list[Fragmento]) -> str:
    if not frags:
        return "No encontré artículos relacionados. Prueba con otras palabras."
    lineas = [f"**Modo sin conexión.** Estos son los artículos más relacionados con *{pregunta}*:\n"]
    for f in frags[:4]:
        resumen = f.texto[:450].rsplit(" ", 1)[0] + ("…" if len(f.texto) > 450 else "")
        lineas.append(f"**[{f.cita}]** {resumen}\n")
    lineas.append("_Configura ANTHROPIC_API_KEY para obtener una respuesta redactada._")
    return "\n".join(lineas)


# Consultas usadas para vincular un incumplimiento de EPP con la norma.
CONSULTA_POR_FALTA = {
    "casco": "uso obligatorio de casco de seguridad equipo de protección personal",
    "chaleco": "ropa de trabajo con cintas reflectivas chaleco visibilidad",
    "lentes": "protección de ojos lentes de seguridad equipo de protección personal",
    "guantes": "protección de manos guantes equipo de protección personal",
    "mascarilla": "protección respiratoria respirador polvo",
    "arnes": "trabajos en altura arnés de seguridad línea de anclaje",
    "botas": "calzado de seguridad zapatos con puntera",
    "orejeras": "protección auditiva ruido tapones orejeras",
    "zona_restringida": "acceso a zonas restringidas señalización áreas de peligro",
    "caida": "caída de personas trabajos en altura accidente reporte",
}


# Artículos revisados a mano en el DS 024-2016-EM (Capítulo VIII: EPP y otros).
# Se muestran primero; la búsqueda semántica completa el resto.
ARTICULOS_CLAVE = {
    "casco": ["81", "44"],
    "chaleco": ["90", "81"],
    "lentes": ["85", "93"],
    "guantes": ["92", "83"],
    "mascarilla": ["86", "88"],
    "arnes": ["134", "89"],
    "botas": ["81", "83"],
    "orejeras": ["81"],
}


def normas_para_falta(buscador: Buscador, falta: str, k: int = 3) -> list[Fragmento]:
    vistos, out = set(), []
    for art in ARTICULOS_CLAVE.get(falta, []):
        for f in buscador.articulo("DS 024-2016-EM", art)[:1]:
            out.append(f)
            vistos.add(f.id)
    q = CONSULTA_POR_FALTA.get(falta, falta)
    for f, _ in buscador.buscar(q, k=k + len(out)):
        if len(out) >= k:
            break
        if f.id not in vistos:
            out.append(f)
            vistos.add(f.id)
    return out
