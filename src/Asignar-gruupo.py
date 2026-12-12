Ejemplos:
    python src/asignar_grupo.py --dia martes --hora 7 --ruta K43_B11 --minutos 98
    python src/asignar_grupo.py --dia jueves --hora 17 --lluvia 20 --ruta K43_B11 --minutos 130
    python src/asignar_grupo.py --dia domingo --hora 10 --ruta L41_Ruta8 --minutos 84
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from agrupar_viajes import preparar_variables
from base_conocimiento import OPCIONES, tiempo_por_opcion
from generar_dataset import DIAS, es_hora_pico

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"
EVENTOS = ["ninguno", "manifestacion", "accidente", "obra"]


def cargar():
    kmeans = joblib.load(MODELOS / "kmeans.joblib")
    escalador = joblib.load(MODELOS / "escalador.joblib")
    info = json.loads((MODELOS / "grupos.json").read_text(encoding="utf-8"))
    resumen = pd.read_csv(RESULTADOS / "resumen_grupos.csv", index_col="grupo")
    return kmeans, escalador, info, resumen


def asignar(dia, hora, ruta, minutos, lluvia=0.0, evento="ninguno", festivo=False, modelos=None):
    """Devuelve un diccionario con el grupo asignado y su descripción."""
    if dia not in DIAS:
        raise ValueError(f"Día no válido: {dia}")
    if not 0 <= hora <= 23:
        raise ValueError("La hora debe estar entre 0 y 23")
    if ruta not in OPCIONES:
        raise ValueError(f"Ruta no válida: {ruta}")
    if evento not in EVENTOS:
        raise ValueError(f"Evento no válido: {evento}")
    if minutos <= 0:
        raise ValueError("Los minutos deben ser mayores que cero")

    kmeans, escalador, info, resumen = modelos or cargar()
    pico = es_hora_pico(dia, festivo, hora)
    dia_operativo = "domingo" if (dia == "domingo" or festivo) else dia
    calculo = tiempo_por_opcion(ruta, dia_operativo, pico)
    if calculo is None:
        raise ValueError(f"La ruta {ruta} no opera ese día (el B11 no funciona domingos ni festivos)")
    estimado = calculo[0]

    viaje = pd.DataFrame([{
        "es_hora_pico": int(pico), "es_fin_de_semana": int(dia in ("sabado", "domingo")),
        "es_festivo": int(festivo), "lluvia_mm": lluvia, "evento_via": evento,
        "diferencia_min": minutos - estimado, "tiempo_real_min": minutos,
    }])
    Z = escalador.transform(preparar_variables(viaje))
    grupo = int(kmeans.predict(Z)[0])
    fila = resumen.loc[grupo]
    return {
        "grupo": grupo,
        "nombre": info["nombres"][str(grupo)],
        "hora_pico": pico,
        "tiempo_estimado_reglas": estimado,
        "minutos": minutos,
        "diferencia": minutos - estimado,
        "promedio_grupo_min": float(fila["tiempo_real_min"]),
        "retraso_grupo_pct": float(fila["porcentaje_retraso"]),
        "viajes_grupo": int(fila["viajes"]),
    }


def main():
    p = argparse.ArgumentParser(description="Asigna un viaje a uno de los grupos de K-means.")
    p.add_argument("--dia", required=True, choices=DIAS)
    p.add_argument("--hora", required=True, type=int, help="hora de salida (0-23)")
    p.add_argument("--ruta", required=True, choices=list(OPCIONES))
    p.add_argument("--minutos", required=True, type=float, help="minutos que duró el viaje")
    p.add_argument("--lluvia", type=float, default=0.0, help="lluvia en mm (0 = seco)")
    p.add_argument("--evento", default="ninguno", choices=EVENTOS)
    p.add_argument("--festivo", action="store_true")
    a = p.parse_args()

    r = asignar(a.dia, a.hora, a.ruta, a.minutos, a.lluvia, a.evento, a.festivo)
    print(f"\nViaje: {a.dia} {a.hora:02d}:00 | ruta {a.ruta} | lluvia {a.lluvia} mm | "
          f"evento: {a.evento} | duró {a.minutos:.0f} min")
    print(f"Tiempo calculado por las reglas de la Actividad 2: {r['tiempo_estimado_reglas']} min "
          f"(diferencia: {r['diferencia']:+.0f} min)")
    print(f"\nGrupo asignado: {r['grupo']} - {r['nombre']}")
    print(f"  Viajes parecidos en el histórico: {r['viajes_grupo']}")
    print(f"  Duración promedio del grupo:      {r['promedio_grupo_min']:.0f} min")
    print(f"  Viajes del grupo con retraso:     {r['retraso_grupo_pct']:.0f} %")


if __name__ == "__main__":
    main()

