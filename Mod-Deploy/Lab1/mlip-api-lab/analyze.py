import json
import os
from typing import Any, Dict
from litellm import completion

# You can replace these with other models as needed but this is the one we suggest for this lab.
MODEL = "groq/llama-3.3-70b-versatile"

api_key = os.environ.get("GROQ_API_KEY")


def get_itinerary(destination: str) -> Dict[str, Any]:
    """
    Returns a JSON-like dict with keys:
      - destination
      - price_range
      - ideal_visit_times
      - top_attractions
    """
    response = completion(
        model=MODEL,
        api_key=api_key,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Genera un itinerario de viaje para {destination}. "
                    "Devuelve SOLO un objeto JSON con estos campos: "
                    "destination (string), "
                    "price_range (string, ej: 'Economico', 'Moderado', 'Lujo'), "
                    "ideal_visit_times (array de strings con los mejores meses o temporadas), "
                    "top_attractions (array de strings con las 5 mejores atracciones)."
                ),
            }
        ],
        response_format={"type": "json_object"},
    )

    data = json.loads(response.choices[0].message.content)

    campos_requeridos = {"destination", "price_range", "ideal_visit_times", "top_attractions"}
    faltantes = campos_requeridos - data.keys()
    if faltantes:
        raise ValueError(f"La respuesta del LLM no tiene los campos requeridos: {faltantes}")

    return data
