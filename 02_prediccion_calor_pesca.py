# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")  # permite generar gráficos sin pantalla
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 0. CONFIGURACIÓN
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DIR_DATOS = os.path.join(BASE, "datos")
DIR_SALIDA = os.path.join(BASE, "resultados")

URL_NINO = "https://raw.githubusercontent.com/ahuang11/oni/master/nino_ml.csv"
ARCHIVO_NINO = os.path.join(DIR_DATOS, "nino_ml.csv")
ARCHIVO_ANCHOVETA = os.path.join(DIR_DATOS, "anchoveta_bcrp_PM05116AA.csv")

URL_BCRP = ("https://estadisticas.bcrp.gob.pe/estadisticas/series/api/"
            "PM05116AA/json/2005/2030")

UMBRALES_ICEN = [
    (-np.inf, -1.4, "Fría fuerte"),
    (-1.4, -1.2, "Fría moderada"),
    (-1.2, -1.0, "Fría débil"),
    (-1.0, 0.4, "Neutra"),
    (0.4, 1.0, "Cálida débil"),
    (1.0, 1.7, "Cálida moderada"),
    (1.7, 3.0, "Cálida fuerte"),
    (3.0, np.inf, "Cálida extraordinaria"),
]

IMPACTO_PESCA = {
    "Neutra": "Afloramiento normal; la anchoveta mantiene su distribución "
              "costera y las temporadas se desarrollan con normalidad.",
    "Cálida débil": "Ligera profundización de la anchoveta; posibles cierres "
                    "de zonas por exceso de juveniles; cuotas algo menores.",
    "Cálida moderada": "La anchoveta se repliega a la costa y hacia el sur; "
                       "baja la disponibilidad, aumentan los juveniles y es "
                       "probable que se reduzca o retrase la temporada.",
    "Cálida fuerte": "Contracción del hábitat frío; cardúmenes profundos y "
                     "dispersos; alto riesgo de suspender temporadas; llegan "
                     "especies de aguas cálidas (perico, atunes, langostino) "
                     "y puede aumentar la concha de abanico en el sur.",
    "Cálida extraordinaria": "Escenario tipo 1982-83/1997-98: colapso temporal "
                             "de la anchoveta, cancelación de temporadas, caída "
                             "fuerte de la harina de pescado, daños a la "
                             "pesca artesanal e infraestructura por lluvias.",
}
for k in ("Fría débil", "Fría moderada", "Fría fuerte"):
    IMPACTO_PESCA[k] = ("Aguas frías: afloramiento intenso, en general "
                        "favorable para la anchoveta (riesgo de menor tamaño "
                        "individual).")

CIUDADES = {  # lat, lon (para el módulo opcional --ciudades)
    "Tumbes": (-3.57, -80.45), "Piura": (-5.19, -80.63),
    "Chiclayo": (-6.77, -79.84), "Trujillo": (-8.11, -79.03),
    "Chimbote": (-9.07, -78.59), "Lima": (-12.05, -77.04),
}

SEMILLA = 42



# 1. CARGA DE DATOS
def descargar(url: str, destino: str, timeout: int = 30) -> bool:
    """Descarga `url` en `destino`. Devuelve True si tuvo éxito."""
    try:
        import requests  # importación diferida: solo si hay internet
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        with open(destino, "wb") as f:
            f.write(r.content)
        return True
    except Exception as exc:  # sin internet, URL caída, etc.
        print(f"  [aviso] No se pudo descargar {url}: {exc}")
        return False


def cargar_nino(offline: bool) -> pd.DataFrame:
    """Carga la serie mensual de índices Niño (descarga o copia local)."""
    if not offline:
        print("1) Descargando índices Niño (NOAA/CPC vía GitHub)...")
        descargar(URL_NINO, ARCHIVO_NINO)
    if not os.path.exists(ARCHIVO_NINO):
        sys.exit("No hay datos: ejecute con internet o copie datos/nino_ml.csv")
    df = pd.read_csv(ARCHIVO_NINO, index_col=0, parse_dates=True)
    df = df.sort_index()
    ult = df["nino1+2"].dropna().index.max()
    print(f"   Serie Niño 1+2: {df['nino1+2'].dropna().index.min():%Y-%m} "
          f"a {ult:%Y-%m}")
    return df


def cargar_anchoveta(offline: bool) -> pd.Series:
    """Desembarque anual de anchoveta (miles de t). Intenta actualizar desde
    la API del BCRP; si falla, usa el CSV incluido (BCRP, PM05116AA)."""
    if not offline:
        try:
            import requests
            js = requests.get(URL_BCRP, timeout=30).json()
            filas = [(int(p["name"]), float(str(p["values"][0]).replace(",", "")))
                     for p in js["periods"]
                     if str(p["values"][0]).replace(".", "").replace(",", "").isdigit()]
            if len(filas) >= 15:
                s = pd.Series(dict(filas), name="anchoveta_miles_t")
                s.index.name = "anio"
                s.to_csv(ARCHIVO_ANCHOVETA)
                print("   Anchoveta actualizada desde la API del BCRP.")
        except Exception as exc:
            print(f"  [aviso] API BCRP no disponible ({exc}); se usa el CSV.")
    s = pd.read_csv(ARCHIVO_ANCHOVETA).set_index("anio")["anchoveta_miles_t"]
    return s.astype(float)


# 2. ANÁLISIS DE TENDENCIA (calor de enero-febrero)
def mann_kendall(x: np.ndarray) -> tuple[float, float]:
    """Prueba de tendencia de Mann-Kendall. Devuelve (Z, p-valor bilateral)."""
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    var_s = n * (n - 1) * (2 * n + 5) / 18
    z = (s - np.sign(s)) / np.sqrt(var_s) if s != 0 else 0.0
    return float(z), float(2 * (1 - stats.norm.cdf(abs(z))))


def pendiente_sen(x: np.ndarray, t: np.ndarray) -> float:
    """Pendiente de Theil-Sen (mediana de pendientes por pares), °C/año."""
    p = [(x[j] - x[i]) / (t[j] - t[i])
         for i in range(len(x) - 1) for j in range(i + 1, len(x))]
    return float(np.median(p))


def tendencia_ene_feb(df: pd.DataFrame) -> dict:
    """Calcula la TSM media de enero-febrero por año y su tendencia."""
    s = df["nino1+2"].dropna()
    s = s[s.index.month <= 2]
    cuenta = s.groupby(s.index.year).count()
    ef = s.groupby(s.index.year).mean()[cuenta == 2]       # años completos
    t = ef.index.values.astype(float)
    lr = stats.linregress(t, ef.values)
    z, p = mann_kendall(ef.values)
    return {
        "serie": ef, "pendiente_ols_c_decada": lr.slope * 10,
        "p_ols": lr.pvalue, "intercepto": lr.intercept,
        "pendiente_sen_c_decada": pendiente_sen(ef.values, t) * 10,
        "mk_z": z, "mk_p": p,
    }


# 3. CONSTRUCCIÓN DEL DATASET PARA EL APRENDIZAJE AUTOMÁTICO
@dataclass
class Dataset:
    tabla: pd.DataFrame      # una fila por año t (predictores) + objetivos t+1
    predictores: list
    mes_corte: int           # último mes observado en el año más reciente
    anio_ultimo: int         # año t del que se predice t+1


def valor(df: pd.DataFrame, col: str, anio: int, mes: int) -> float:
    """Devuelve df[col] en (anio, mes) o NaN si no existe."""
    try:
        return float(df.loc[pd.Timestamp(anio, mes, 1), col])
    except KeyError:
        return np.nan


def ultimo_mes(df: pd.DataFrame, col: str, anio: int) -> int:
    """Último mes con dato de `col` dentro de `anio`."""
    s = df[col].dropna()
    s = s[s.index.year == anio]
    return int(s.index.month.max()) if len(s) else 0


def construir_dataset(df: pd.DataFrame) -> Dataset:
    """Crea los predictores del año t (meses hasta el corte) y los objetivos
    del año t+1 (enero, febrero, promedio ene-feb y promedio ene-jun).

    Predictores (todos anomalías, para quitar la estacionalidad):
      n12_m0, n12_m1, n12_m2 : anomalía Niño 1+2 en los 3 últimos meses
      n34_m0, n34_m1, n34_m2 : anomalía Niño 3.4 en los 3 últimos meses
      dn12, dn34             : cambio en esos 3 meses (¿se calienta o enfría?)
      t300e                  : contenido de calor 0-300 m, Pacífico este
      wwvc                   : volumen de agua cálida, Pacífico central
      u850w                  : anomalía de viento zonal a 850 hPa (oeste)
    """
    anio_ult = int(df["nino1+2"].dropna().index.max().year)
    corte = ultimo_mes(df, "nino1+2", anio_ult)
    if corte < 3:  # muy pocos meses: usar el año anterior como base
        anio_ult -= 1
        corte = 12
    m2, m1, m0 = corte - 2, corte - 1, corte
    c_t300 = min(corte, ultimo_mes(df, "t300_e_anom", anio_ult) or corte)
    c_wwv = min(corte, ultimo_mes(df, "wwv_c_anom", anio_ult) or corte)
    c_u850 = min(corte, ultimo_mes(df, "u850_w_anom", anio_ult) or corte)

    # Climatología 1991-2020 de enero y febrero (TSM - anomalía)
    clima = (df["nino1+2"] - df["nino1+2_anom"]).dropna()
    clima = clima["1991":"2020"]
    clima_mes = clima.groupby(clima.index.month).mean()

    filas = []
    for a in range(int(df.index.year.min()), anio_ult + 1):
        f = {"anio": a}
        for etiqueta, mes in (("m2", m2), ("m1", m1), ("m0", m0)):
            f[f"n12_{etiqueta}"] = valor(df, "nino1+2_anom", a, mes)
            f[f"n34_{etiqueta}"] = valor(df, "nino3.4_anom", a, mes)
        f["dn12"] = f["n12_m0"] - f["n12_m2"]
        f["dn34"] = f["n34_m0"] - f["n34_m2"]
        f["t300e"] = valor(df, "t300_e_anom", a, c_t300)
        f["wwvc"] = valor(df, "wwv_c_anom", a, c_wwv) / 1e14  # escala legible
        f["u850w"] = valor(df, "u850_w_anom", a, c_u850)
        # Objetivos (año siguiente)
        ene = valor(df, "nino1+2", a + 1, 1)
        feb = valor(df, "nino1+2", a + 1, 2)
        f["y_sst_ene"], f["y_sst_feb"] = ene, feb
        f["y_anom_ene_feb"] = np.nanmean([valor(df, "nino1+2_anom", a + 1, 1),
                                          valor(df, "nino1+2_anom", a + 1, 2)]) \
            if not (np.isnan(ene) or np.isnan(feb)) else np.nan
        sem = [valor(df, "nino1+2_anom", a + 1, m) for m in range(1, 7)]
        f["y_anom_ene_jun"] = np.mean(sem) if not np.isnan(sem).any() else np.nan
        filas.append(f)

    tabla = pd.DataFrame(filas).set_index("anio")
    preds = ["n12_m2", "n12_m1", "n12_m0", "n34_m2", "n34_m1", "n34_m0",
             "dn12", "dn34", "t300e", "wwvc", "u850w"]
    tabla = tabla.dropna(subset=preds)
    tabla.attrs["clima_ene"] = float(clima_mes.loc[1])
    tabla.attrs["clima_feb"] = float(clima_mes.loc[2])
    return Dataset(tabla, preds, corte, anio_ult)


# 4. MODELOS DE MACHINE LEARNING
def crear_modelos() -> dict:
    """Modelos candidatos. Se eligen modelos que funcionan con pocos datos."""
    return {
        "Ridge (regresión lineal regularizada)": make_pipeline(
            StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40))),
        "Random Forest": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, random_state=SEMILLA),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, max_depth=2, learning_rate=0.03,
            subsample=0.8, random_state=SEMILLA),
    }


def metricas(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))),
            "MAE": float(np.mean(np.abs(e))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))}


def entrenar_y_predecir(ds: Dataset, objetivo: str) -> dict:
    """Valida con Leave-One-Out, compara con líneas base, entrena con todos
    los años y predice el año siguiente al último observado."""
    tr = ds.tabla.dropna(subset=[objetivo])
    X, y = tr[ds.predictores].values, tr[objetivo].values
    x_nuevo = ds.tabla.loc[[ds.anio_ultimo], ds.predictores].values

    res = {"n_anios": len(tr), "anios": [int(tr.index.min()), int(tr.index.max())],
           "modelos": {}}
    preds_loo, preds_new = {}, {}
    for nombre, modelo in crear_modelos().items():
        p = cross_val_predict(modelo, X, y, cv=LeaveOneOut())
        modelo.fit(X, y)
        preds_loo[nombre] = p
        preds_new[nombre] = float(modelo.predict(x_nuevo)[0])
        res["modelos"][nombre] = metricas(y, p)
        if nombre == "Random Forest":
            res["importancias"] = dict(zip(ds.predictores,
                                           modelo.feature_importances_.round(4)))

    # Ensamble: promedio de los tres modelos (reduce la varianza)
    p_ens = np.mean(list(preds_loo.values()), axis=0)
    res["modelos"]["Ensamble (promedio)"] = metricas(y, p_ens)
    preds_loo["Ensamble (promedio)"] = p_ens
    preds_new["Ensamble (promedio)"] = float(np.mean(list(preds_new.values())))

    # Líneas base para saber si el modelo aporta: climatología y persistencia
    res["base_climatologia"] = metricas(y, np.full_like(y, y.mean()))
    if objetivo.startswith("y_anom"):
        res["base_persistencia"] = metricas(y, tr["n12_m0"].values)

    mejor = min(res["modelos"], key=lambda k: res["modelos"][k]["RMSE"])
    resid = preds_loo[mejor] - y
    q05, q95 = np.quantile(resid, [0.05, 0.95])
    res.update({
        "mejor_modelo": mejor,
        "prediccion": preds_new[mejor],
        "predicciones_por_modelo": preds_new,
        "intervalo_90": [preds_new[mejor] - q95, preds_new[mejor] - q05],
        "loo_observado": y.tolist(), "loo_predicho": preds_loo[mejor].tolist(),
        "loo_anios": tr.index.tolist(),
    })
    # Advertencia de extrapolación: ¿predictores fuera del rango histórico?
    fuera = [c for c in ds.predictores
             if not (tr[c].min() <= ds.tabla.loc[ds.anio_ultimo, c] <= tr[c].max())]
    res["predictores_fuera_de_rango"] = fuera
    return res


def clasificar_icen(anomalia: float) -> str:
    for lo, hi, nombre in UMBRALES_ICEN:
        if lo <= anomalia < hi:
            return nombre
    return "Sin clasificar"


# 5. IMPACTO EN LA PESCA
def modelo_pesca(df: pd.DataFrame, anch: pd.Series, anom_ene_jun_pred: float,
                 intervalo_anom: list) -> dict:
    """Regresión log-lineal: ln(desembarque anual de anchoveta) ~ anomalía media
    de TSM Niño 1+2 de enero a junio del mismo año (período de la primera
    temporada y del reclutamiento). Se usa el logaritmo porque el desembarque
    no puede ser negativo y el efecto del calor es multiplicativo (cada °C
    adicional reduce el desembarque en un porcentaje)."""
    a = df["nino1+2_anom"].dropna()
    a = a[a.index.month <= 6]
    cnt = a.groupby(a.index.year).count()
    x_hist = a.groupby(a.index.year).mean()[cnt == 6]
    datos = pd.concat([x_hist.rename("anom_ene_jun"), anch], axis=1,
                      join="inner").dropna()
    x = datos["anom_ene_jun"].values
    y = np.log(datos["anchoveta_miles_t"].values)
    lr = stats.linregress(x, y)
    n = len(x)
    resid = y - (lr.intercept + lr.slope * x)
    s = np.sqrt(np.sum(resid ** 2) / (n - 2))
    t = stats.t.ppf(0.95, n - 2)

    def pred(x0: float) -> tuple[float, float, float]:
        """Predicción e intervalo de predicción al 90 % (escala original)."""
        y0 = lr.intercept + lr.slope * x0
        se = s * np.sqrt(1 + 1 / n + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
        return float(np.exp(y0)), float(np.exp(y0 - t * se)), float(np.exp(y0 + t * se))

    y0, lo, hi = pred(anom_ene_jun_pred)
    # Control: lo que el modelo habría estimado para el año en curso, si su
    # anomalía ene-jun ya se observó pero el desembarque aún no se publica.
    control = {int(k): pred(v)[0] for k, v in x_hist.items()
               if k not in datos.index and k > datos.index.max()}
    return {
        "datos": datos, "intercepto": lr.intercept, "pendiente_log": lr.slope,
        "factor_por_C": float(np.exp(lr.slope)), "r": lr.rvalue, "p": lr.pvalue,
        "n": n, "promedio_historico": float(np.exp(y).mean()),
        "pred_2027": y0, "pi90": [lo, hi],
        "escenario_anom_min": pred(intervalo_anom[0])[0],
        "escenario_anom_max": pred(intervalo_anom[1])[0],
        "control": control, "x_control": {int(k): float(v) for k, v in x_hist.items()
                                           if int(k) in control},
    }

# 6. (OPCIONAL) TEMPERATURA DEL AIRE EN CIUDADES COSTERAS
def temperatura_ciudades(ef_sst: pd.Series, sst_pred: float) -> pd.DataFrame | None:
    """Descarga la temperatura media diaria del aire (reanálisis ERA5 vía
    Open-Meteo), calcula el promedio de enero-febrero por año y ajusta una
    regresión T_aire = a + b·TSM_Niño1+2 para cada ciudad. Con la TSM
    pronosticada estima la temperatura del aire del próximo verano."""
    try:
        import requests
    except ImportError:
        print("  [aviso] Instale 'requests' para usar --ciudades.")
        return None
    filas = []
    fin = pd.Timestamp.today().normalize() - pd.Timedelta(days=7)
    for ciudad, (lat, lon) in CIUDADES.items():
        url = ("https://archive-api.open-meteo.com/v1/archive"
               f"?latitude={lat}&longitude={lon}&start_date=1982-01-01"
               f"&end_date={fin:%Y-%m-%d}&daily=temperature_2m_mean"
               "&timezone=America%2FLima")
        try:
            js = requests.get(url, timeout=60).json()
            serie = pd.Series(js["daily"]["temperature_2m_mean"],
                              index=pd.to_datetime(js["daily"]["time"]),
                              dtype=float).dropna()
        except Exception as exc:
            print(f"  [aviso] {ciudad}: no se pudo descargar ({exc})")
            continue
        ef = serie[serie.index.month <= 2]
        ef = ef.groupby(ef.index.year).mean()
        datos = pd.concat([ef.rename("t_aire"), ef_sst.rename("sst")],
                          axis=1, join="inner").dropna()
        if len(datos) < 10:
            continue
        lr = stats.linregress(datos["sst"], datos["t_aire"])
        normal = datos.loc[1991:2020, "t_aire"].mean()
        t_pred = lr.intercept + lr.slope * sst_pred
        filas.append({"ciudad": ciudad, "r": round(lr.rvalue, 3),
                      "°C_aire_por_°C_mar": round(lr.slope, 2),
                      "normal_1991_2020": round(normal, 1),
                      "pronostico_ene_feb": round(t_pred, 1),
                      "anomalia": round(t_pred - normal, 1)})
    return pd.DataFrame(filas) if filas else None

# 7. GRÁFICOS
def graficar(df, tend, ds, r_ef, r_ej, pesca, anio_pred, carpeta):
    os.makedirs(carpeta, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    azul, rojo, gris = "#1d4e89", "#c0392b", "#7f8c8d"

    # (a) Tendencia de la TSM de enero-febrero
    ef = tend["serie"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ef.index, ef.values, "o-", color=azul, ms=3.5, lw=1.2,
            label="TSM media ene-feb (observada)")
    tt = np.array(ef.index)
    ax.plot(tt, tend["intercepto"] + tend["pendiente_ols_c_decada"] / 10 * tt,
            "--", color=gris, label=f"Tendencia: {tend['pendiente_ols_c_decada']:+.2f} °C/década")
    ss = ds.tabla.attrs["clima_ene"] / 2 + ds.tabla.attrs["clima_feb"] / 2
    sst_pred = ss + r_ef["prediccion"]
    lo, hi = ss + r_ef["intervalo_90"][0], ss + r_ef["intervalo_90"][1]
    ax.errorbar([anio_pred], [sst_pred], yerr=[[sst_pred - lo], [hi - sst_pred]],
                fmt="D", color=rojo, capsize=4, label=f"Pronóstico IA {anio_pred} (IC 90 %)")
    ax.set_ylabel("°C")
    ax.set_title("Mar frente al Perú (Niño 1+2): temperatura de enero-febrero")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "fig1_tendencia_ene_feb.png"), dpi=160)
    plt.close(fig)

    # (b) Anomalía mensual reciente + pronóstico
    a = df["nino1+2_anom"].dropna()["2022":]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(a.index, a.values, width=25,
           color=[rojo if v >= 0.4 else ("#2e86c1" if v <= -1.0 else gris) for v in a.values])
    for lo_, hi_, nom in UMBRALES_ICEN[4:]:
        ax.axhline(lo_, color="#ddd", lw=0.8, zorder=0)
        ax.text(a.index[0], lo_ + 0.05, nom, fontsize=7, color=gris)
    xf = pd.Timestamp(anio_pred, 1, 31)
    ax.errorbar([xf], [r_ef["prediccion"]],
                yerr=[[r_ef["prediccion"] - r_ef["intervalo_90"][0]],
                      [r_ef["intervalo_90"][1] - r_ef["prediccion"]]],
                fmt="D", color="black", capsize=4, label=f"Pronóstico ene-feb {anio_pred}")
    ax.set_ylabel("Anomalía de TSM (°C)")
    ax.set_title("Anomalía mensual Niño 1+2 y pronóstico del modelo")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "fig2_anomalia_reciente.png"), dpi=160)
    plt.close(fig)

    # (c) Validación Leave-One-Out: observado vs. predicho
    obs, pre = np.array(r_ef["loo_observado"]), np.array(r_ef["loo_predicho"])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.scatter(obs, pre, color=azul, s=22)
    for an, o, p in zip(r_ef["loo_anios"], obs, pre):
        if abs(o) > 1.0:
            ax.annotate(str(an + 1), (o, p), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
    lim = [min(obs.min(), pre.min()) - .3, max(obs.max(), pre.max()) + .3]
    ax.plot(lim, lim, "--", color=gris, lw=1)
    m = r_ef["modelos"][r_ef["mejor_modelo"]]
    ax.set_xlabel("Anomalía observada ene-feb (°C)")
    ax.set_ylabel("Anomalía predicha (°C)")
    ax.set_title(f"Validación LOO · {r_ef['mejor_modelo']}\n"
                 f"RMSE={m['RMSE']:.2f} °C · R²={m['R2']:.2f}", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "fig3_validacion_loo.png"), dpi=160)
    plt.close(fig)

    # (d) Importancia de predictores (Random Forest)
    imp = pd.Series(r_ef["importancias"]).sort_values()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(imp.index, imp.values, color=azul)
    ax.set_title("Importancia de predictores (Random Forest)")
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "fig4_importancias.png"), dpi=160)
    plt.close(fig)

    # (e) Pesca: anchoveta vs. anomalía ene-jun
    d = pesca["datos"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(d["anom_ene_jun"], d["anchoveta_miles_t"], color=azul, s=26)
    for an, row in d.iterrows():
        ax.annotate(str(an), (row["anom_ene_jun"], row["anchoveta_miles_t"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    xs = np.linspace(min(d["anom_ene_jun"].min(), r_ej["intervalo_90"][0]) - .2,
                     max(d["anom_ene_jun"].max(), r_ej["intervalo_90"][1]) + .2, 50)
    ax.plot(xs, np.exp(pesca["intercepto"] + pesca["pendiente_log"] * xs),
            "--", color=gris, label=f"Regresión log-lineal (r = {pesca['r']:.2f})")
    ax.errorbar([r_ej["prediccion"]], [pesca["pred_2027"]],
                yerr=[[pesca["pred_2027"] - pesca["pi90"][0]],
                      [pesca["pi90"][1] - pesca["pred_2027"]]],
                fmt="D", color=rojo, capsize=4, label=f"Estimación {anio_pred} (IP 90 %)")
    ax.set_xlabel("Anomalía media de TSM Niño 1+2, enero-junio (°C)")
    ax.set_ylabel("Anchoveta desembarcada (miles de t)")
    ax.set_title("Más calor en el mar, menos anchoveta (BCRP, 2005-2025)")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(carpeta, "fig5_pesca_anchoveta.png"), dpi=160)
    plt.close(fig)


# 8. PROGRAMA PRINCIPAL
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("--offline", action="store_true", help="usar solo ./datos/")
    ap.add_argument("--ciudades", action="store_true",
                    help="estimar temperatura del aire en ciudades costeras")
    ap.add_argument("--salida", default=DIR_SALIDA)
    args = ap.parse_args()

    df = cargar_nino(args.offline)
    anch = cargar_anchoveta(args.offline)

    print("2) Tendencia del calor de enero-febrero...")
    tend = tendencia_ene_feb(df)
    print(f"   {tend['pendiente_ols_c_decada']:+.2f} °C/década (OLS, p={tend['p_ols']:.3f}); "
          f"Sen={tend['pendiente_sen_c_decada']:+.2f}; Mann-Kendall p={tend['mk_p']:.3f}")

    print("3) Dataset y modelos de Machine Learning...")
    ds = construir_dataset(df)
    anio_pred = ds.anio_ultimo + 1
    meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"]
    print(f"   Predictores hasta {meses[ds.mes_corte - 1]}-{ds.anio_ultimo}; "
          f"se pronostica ene-feb {anio_pred}.")

    r_ef = entrenar_y_predecir(ds, "y_anom_ene_feb")
    r_ene = entrenar_y_predecir(ds, "y_sst_ene")
    r_feb = entrenar_y_predecir(ds, "y_sst_feb")
    r_ej = entrenar_y_predecir(ds, "y_anom_ene_jun")

    clima_ef = (ds.tabla.attrs["clima_ene"] + ds.tabla.attrs["clima_feb"]) / 2
    categoria = clasificar_icen(r_ef["prediccion"])

    print("\n   Validación cruzada Leave-One-Out (anomalía ene-feb):")
    tabla_m = pd.DataFrame(r_ef["modelos"]).T
    tabla_m.loc["Línea base: climatología"] = pd.Series(r_ef["base_climatologia"])
    tabla_m.loc["Línea base: persistencia"] = pd.Series(r_ef["base_persistencia"])
    print(tabla_m.round(3).to_string())

    print("4) Impacto en la pesca...")
    pesca = modelo_pesca(df, anch, r_ej["prediccion"], r_ej["intervalo_90"])

    ciudades = None
    if args.ciudades:
        print("5) Temperatura del aire en ciudades costeras (Open-Meteo/ERA5)...")
        ciudades = temperatura_ciudades(tend["serie"], clima_ef + r_ef["prediccion"])
        if ciudades is not None:
            print(ciudades.to_string(index=False))

    os.makedirs(args.salida, exist_ok=True)
    graficar(df, tend, ds, r_ef, r_ej, pesca, anio_pred, args.salida)
    tabla_m.round(4).to_csv(os.path.join(args.salida, "metricas_modelos.csv"))
    ds.tabla.to_csv(os.path.join(args.salida, "dataset_modelo.csv"))
    if ciudades is not None:
        ciudades.to_csv(os.path.join(args.salida, "temperatura_ciudades.csv"), index=False)

    resumen = {
        "datos_hasta": f"{ds.anio_ultimo}-{ds.mes_corte:02d}",
        "anio_pronosticado": anio_pred,
        "tendencia": {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in tend.items() if k != "serie"},
        "clima_1991_2020_ene_feb_C": round(clima_ef, 2),
        "anomalia_ene_feb": {
            "modelo": r_ef["mejor_modelo"], "prediccion_C": round(r_ef["prediccion"], 2),
            "ic90_C": [round(v, 2) for v in r_ef["intervalo_90"]],
            "por_modelo": {k: round(v, 2) for k, v in r_ef["predicciones_por_modelo"].items()},
            "metricas_loo": r_ef["modelos"], "base_climatologia": r_ef["base_climatologia"],
            "base_persistencia": r_ef["base_persistencia"],
            "predictores_fuera_de_rango": r_ef["predictores_fuera_de_rango"],
            "importancias_rf": r_ef["importancias"],
        },
        "tsm_ene_feb_pronosticada_C": round(clima_ef + r_ef["prediccion"], 2),
        "tsm_enero_C": {"prediccion": round(r_ene["prediccion"], 2),
                        "ic90": [round(v, 2) for v in r_ene["intervalo_90"]],
                        "modelo": r_ene["mejor_modelo"],
                        "clima": round(ds.tabla.attrs["clima_ene"], 2)},
        "tsm_febrero_C": {"prediccion": round(r_feb["prediccion"], 2),
                          "ic90": [round(v, 2) for v in r_feb["intervalo_90"]],
                          "modelo": r_feb["mejor_modelo"],
                          "clima": round(ds.tabla.attrs["clima_feb"], 2)},
        "categoria_icen": categoria,
        "anomalia_ene_jun": {"prediccion_C": round(r_ej["prediccion"], 2),
                             "ic90_C": [round(v, 2) for v in r_ej["intervalo_90"]],
                             "modelo": r_ej["mejor_modelo"]},
        "pesca": {
            "r": round(pesca["r"], 3), "p": round(pesca["p"], 4), "n": pesca["n"],
            "factor_por_cada_C": round(pesca["factor_por_C"], 3),
            "anomalia_usada_C": round(r_ej["prediccion"], 2),
            "control_anio_en_curso": {str(k): {"anom_ene_jun": round(pesca["x_control"][k], 2),
                                              "estimado_miles_t": round(v, 1)}
                                     for k, v in pesca["control"].items()},
            "escenarios_miles_t": [round(pesca["escenario_anom_max"], 1),
                                   round(pesca["escenario_anom_min"], 1)],
            "promedio_2005_2025_miles_t": round(pesca["promedio_historico"], 1),
            "anchoveta_estimada_miles_t": round(pesca["pred_2027"], 1),
            "ip90_miles_t": [round(v, 1) for v in pesca["pi90"]],
            "impacto_esperado": IMPACTO_PESCA.get(categoria, ""),
        },
        "ciudades": None if ciudades is None else ciudades.to_dict(orient="records"),
    }
    with open(os.path.join(args.salida, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2, default=float)

    # Reporte en consola
    print("\n" + "=" * 70)
    print(f" PRONÓSTICO ENERO-FEBRERO {anio_pred} · Mar peruano (Niño 1+2)")
    print("=" * 70)
    print(f" TSM normal ene-feb (1991-2020): {clima_ef:.2f} °C")
    print(f" Anomalía pronosticada         : {r_ef['prediccion']:+.2f} °C "
          f"(IC 90 %: {r_ef['intervalo_90'][0]:+.2f} a {r_ef['intervalo_90'][1]:+.2f})")
    print(f" TSM pronosticada ene-feb      : {clima_ef + r_ef['prediccion']:.2f} °C")
    print(f"   Enero  : {r_ene['prediccion']:.2f} °C  | Febrero: {r_feb['prediccion']:.2f} °C")
    print(f" Magnitud (umbrales ICEN)      : {categoria}")
    if r_ef["predictores_fuera_de_rango"]:
        print(" ¡Atención! Predictores fuera del rango histórico (extrapolación): "
              + ", ".join(r_ef["predictores_fuera_de_rango"]))
    print(f"\n PESCA · anchoveta {anio_pred}: ~{pesca['pred_2027']:,.0f} miles de t "
          f"(IP 90 %: {pesca['pi90'][0]:,.0f} a {pesca['pi90'][1]:,.0f}); "
          f"promedio 2005-2025: {pesca['promedio_historico']:,.0f}")
    print(f"   Cada +1 °C de anomalía ene-jun multiplica el desembarque por "
          f"{pesca['factor_por_C']:.2f} (r={pesca['r']:.2f}, p={pesca['p']:.3f}, n={pesca['n']})")
    for k, v in pesca["control"].items():
        print(f"   Control {k}: anomalía ene-jun observada {pesca['x_control'][k]:+.2f} °C "
              f"→ el modelo estima {v:,.0f} miles de t")
    print(" " + IMPACTO_PESCA.get(categoria, ""))
    print(f"\n Resultados y figuras en: {args.salida}")


if __name__ == "__main__":
    main()
