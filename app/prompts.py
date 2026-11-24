"""Prompts versionados: cada versión es un archivo YAML en prompts/ con una huella SHA-256.

La versión y la huella viajan en cada traza de MLflow y en cada corrida de evaluación,
de modo que un cambio de prompt es tan trazable como un cambio de modelo.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import yaml

import config


@lru_cache(maxsize=None)
def cargar(version: str, ruta: Path | None = None) -> dict:
    ruta = ruta or config.RUTA_PROMPTS
    archivo = ruta / f"asistente_{version}.yaml"
    if not archivo.exists():
        raise ValueError(f"No existe la versión de prompt '{version}' ({archivo})")
    crudo = archivo.read_text(encoding="utf-8")
    p = yaml.safe_load(crudo)
    p["huella"] = hashlib.sha256(crudo.encode()).hexdigest()[:12]
    return p


def disponibles(ruta: Path | None = None) -> list[str]:
    ruta = ruta or config.RUTA_PROMPTS
    return sorted(m.group(1) for f in ruta.glob("asistente_*.yaml") if (m := re.match(r"asistente_(.+)\.yaml", f.name)))


def construir_contexto(fragmentos: list[dict]) -> str:
    return "\n\n".join(f"[{f['doc_id']}, p.{f['pagina']}] {f['referencia']} — {f['titulo']}\n{f['texto']}"
                       for f in fragmentos)


# ---------------------------------------------------------------- análisis de la respuesta
PATRON_CITA = re.compile(r"\[(\d+)\s*(?:,\s*p\.?\s*(\d+))?\]")
FRASES_ABSTENCION = ("no encuentro información suficiente", "no existe información suficiente",
                     "no hay información suficiente", "no se encuentra información", "no contiene información")


def citas(respuesta: str) -> list[dict]:
    return [{"doc_id": m.group(1), "pagina": int(m.group(2)) if m.group(2) else None}
            for m in PATRON_CITA.finditer(respuesta)]


def analizar_respuesta(respuesta: str, fragmentos: list[dict]) -> dict:
    """Citas encontradas, citas que no corresponden a fragmentos recuperados y abstención."""
    recuperados = {f["doc_id"] for f in fragmentos}
    cs = citas(respuesta)
    invalidas = [c for c in cs if c["doc_id"] not in recuperados]
    texto = respuesta.lower()
    return {"citas": cs, "citas_invalidas": invalidas,
            "abstencion": any(f in texto for f in FRASES_ABSTENCION)}
