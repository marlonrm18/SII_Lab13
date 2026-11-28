# -*- coding: utf-8 -*-

import argparse
import os
import re

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados_ux")


# A) PRUEBAS AUTOMÁTICAS
def luminancia(hex_color: str) -> float:
    """Luminancia relativa según WCAG 2.1."""
    h = hex_color.lstrip("#")
    canales = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in canales]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contraste(c1: str, c2: str) -> float:
    """Razón de contraste WCAG entre dos colores (1 a 21)."""
    l1, l2 = sorted([luminancia(c1), luminancia(c2)], reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def variables_css(ruta_css: str) -> dict:
    """Lee las variables --c-* del bloque :root de la hoja de estilos."""
    texto = open(ruta_css, encoding="utf-8").read()
    raiz = texto[texto.find(":root"):texto.find("}", texto.find(":root"))]
    return dict(re.findall(r"(--c-[\w-]+):\s*(#[0-9a-fA-F]{6})", raiz))


def pruebas_contraste(ruta_css: str) -> pd.DataFrame:
    """Pares texto/fondo usados por la interfaz (ver styles.css)."""
    v = variables_css(ruta_css)
    pares = [
        ("Texto principal sobre blanco", "--c-ink", "--c-surface"),
        ("Texto secundario (.kpi__label) sobre blanco", "--c-ink-2", "--c-surface"),
        ("Texto atenuado (.td-muted, .hint, .sub) sobre blanco", "--c-ink-3", "--c-surface"),
        ("Texto atenuado sobre fondo de página", "--c-ink-3", "--c-bg"),
        ("Badge advertencia (BAJO STOCK, PENDIENTE)", "--c-warn", "--c-warn-soft"),
        ("Badge OK (ACTIVO, ENTREGADA)", "--c-ok", "--c-ok-soft"),
        ("Badge peligro (CRÍTICA, AGOTADO)", "--c-danger", "--c-danger-soft"),
        ("Badge IA (PRIORIZADA)", "--c-ia", "--c-ia-soft"),
        ("Badge info (EN TRÁNSITO)", "--c-info", "--c-info-soft"),
        ("Texto blanco sobre botón primario", None, "--c-primary"),
    ]
    filas = []
    for nombre, fg, bg in pares:
        c_fg = "#ffffff" if fg is None else v[fg]
        cr = contraste(c_fg, v[bg])
        filas.append({"par": nombre, "texto": c_fg, "fondo": v[bg],
                      "contraste": round(cr, 2),
                      "WCAG_AA_texto_normal(4.5)": "Cumple" if cr >= 4.5 else "No cumple"})
    return pd.DataFrame(filas)


def pruebas_navegador(ruta_html: str) -> dict:
    """Pruebas dinámicas con Playwright (Chromium sin interfaz)."""
    from playwright.sync_api import sync_playwright
    url = "file://" + os.path.abspath(ruta_html)
    r = {}
    with sync_playwright() as p:
        nav = p.chromium.launch()
        pg = nav.new_page(viewport={"width": 1366, "height": 820})
        errores = []
        pg.on("pageerror", lambda e: errores.append(str(e)))
        pg.goto(url)
        pg.wait_for_timeout(500)
        r["errores_js"] = len(errores)
        # Vista Proveedores: botones de acción de solo icono en la tabla
        pg.click('.nav__item[data-view="log-proveedores"]')
        pg.wait_for_timeout(200)
        r["botones_icono_total"] = pg.evaluate(
            "() => document.querySelectorAll('.mini-btn,.icon-btn').length")
        r["botones_icono_sin_aria_label"] = pg.evaluate(
            "() => [...document.querySelectorAll('.mini-btn,.icon-btn')]"
            ".filter(b => !b.getAttribute('aria-label')).length")
        # Formulario "Nuevo proveedor"
        pg.click('[data-prov="new"]')
        pg.wait_for_timeout(200)
        r["campos_formulario"] = pg.evaluate(
            "() => document.querySelectorAll('#modal input,#modal select').length")
        r["campos_con_label_asociado"] = pg.evaluate(
            "() => [...document.querySelectorAll('#modal input,#modal select')]"
            ".filter(i => i.labels && i.labels.length).length")
        r["campos_obligatorios_con_required"] = pg.evaluate(
            "() => document.querySelectorAll('#modal [required]').length")
        r["foco_dentro_del_modal"] = pg.evaluate(
            "() => document.querySelector('#modal').contains(document.activeElement)")
        pg.click("#modal button[type=submit]")      # envío del formulario vacío
        pg.wait_for_timeout(300)
        r["mensaje_tras_envio_vacio"] = pg.inner_text("#toastStack").strip()
        r["region_aria_live_en_toasts"] = pg.evaluate(
            "() => !!document.querySelector('#toastStack').getAttribute('aria-live')")
        # Diseño adaptable: ¿hay desplazamiento horizontal en un móvil?
        m = nav.new_page(viewport={"width": 390, "height": 844})
        m.goto(url)
        m.wait_for_timeout(400)
        r["scroll_horizontal_movil"] = m.evaluate(
            "() => document.documentElement.scrollWidth > window.innerWidth")
        nav.close()
    return r


# B) LISTA DE VERIFICACIÓN (ISO/IEC 25010:2023 · Capacidad de interacción)
CRITERIOS = [
    # (subcaracterística, criterio, puntaje, evidencia)
    ("Reconocibilidad de la adecuación", "El Panel COER muestra al ingresar los KPI y alertas que necesita el coordinador", 2,
     "KPI de cobertura, stock mínimo, caducidad y solicitudes críticas en la primera pantalla"),
    ("Reconocibilidad de la adecuación", "Las vistas corresponden a los procesos del módulo (P1-P4)", 2,
     "Menú: Proveedores, Inventario, Solicitudes, Órdenes y Confirmación de entrega"),
    ("Capacidad de aprendizaje", "Ubicación clara: migas de pan y títulos con propósito", 2,
     "Breadcrumb 'Logística › Proveedores' y subtítulo en cada vista"),
    ("Capacidad de aprendizaje", "Lenguaje del usuario, sin jerga técnica", 0,
     "Subtítulos visibles con 'invocaIA(id_solicitud)', 'UC-LG-06/07', 'EXT-01', 'recurso_proveedor'"),
    ("Operabilidad", "Búsqueda y filtro en listas largas", 2,
     "Caja 'Buscar proveedor/recurso' filtra la tabla en tiempo real"),
    ("Operabilidad", "Funciona en móvil (390 px) sin desplazamiento horizontal", 2,
     "Menú hamburguesa y tablas con scroll interno"),
    ("Operabilidad", "Operable con teclado: foco pasa al modal al abrirlo y Esc lo cierra", 1,
     "Esc cierra el modal, pero el foco queda en la página de fondo"),
    ("Protección contra errores del usuario", "Valida campos obligatorios y formatos antes de guardar", 0,
     "Un formulario vacío muestra 'Proveedor guardado y RUC validado (SUNAT)'"),
    ("Protección contra errores del usuario", "Confirmación o deshacer en acciones críticas", 0,
     "'Aprobar y generar' orden de distribución se ejecuta con un clic"),
    ("Protección contra errores del usuario", "Permite cancelar y salir de un formulario", 2,
     "Botón Cancelar, icono cerrar y tecla Esc"),
    ("Compromiso del usuario", "Interfaz consistente y agradable (colores, iconos, tarjetas)", 2,
     "Sistema de diseño con variables CSS; color de acento por módulo"),
    ("Compromiso del usuario", "Retroalimentación inmediata de cada acción", 2,
     "Mensajes emergentes (toasts) tras guardar, priorizar o sincronizar"),
    ("Inclusividad", "Contraste mínimo 4,5:1 en todo el texto (WCAG 2.1 AA)", 0,
     "Texto atenuado #8190a5: 3,25:1 sobre blanco y 2,89:1 sobre el fondo"),
    ("Inclusividad", "El estado no se comunica solo con color", 2,
     "Los badges muestran texto (CRÍTICA, AGOTADO, ACTIVO)"),
    ("Inclusividad", "Campos con etiqueta asociada para lectores de pantalla", 0,
     "Las <label> no tienen 'for' ni envuelven al campo: 0 de 5 asociadas"),
    ("Inclusividad", "Idioma de la página declarado", 2, "<html lang=\"es\">"),
    ("Asistencia al usuario", "Ayudas contextuales en campos con formato", 2,
     "Pista 'formato (10|15|17|20)+9 dígitos' en el RUC"),
    ("Asistencia al usuario", "Botones de solo icono con nombre accesible", 1,
     "Tienen 'title' pero no 'aria-label'"),
    ("Asistencia al usuario", "Mensajes anunciados a tecnologías de apoyo", 0,
     "Los toasts duran 3 s y su contenedor no tiene aria-live"),
    ("Autodescriptividad", "Explica qué hace el motor de IA", 2,
     "Banner: la IA combina riesgo de zona, población y tiempo sin atención"),
    ("Autodescriptividad", "Explica el resultado de la IA en cada caso", 1,
     "Se muestra 'Score IA %' sin desglosar qué factor pesó más"),
]


def evaluar(resultados_auto: dict | None) -> pd.DataFrame:
    """Ajusta los puntajes con la evidencia automática (si existe) y
    devuelve la tabla de criterios."""
    df = pd.DataFrame(CRITERIOS, columns=["subcaracteristica", "criterio", "puntaje", "evidencia"])
    if resultados_auto:
        ra = resultados_auto
        def set_(texto, puntaje, evidencia):
            i = df.index[df["criterio"].str.contains(texto, regex=False)][0]
            df.loc[i, ["puntaje", "evidencia"]] = [puntaje, evidencia]
        set_("etiqueta asociada", 2 if ra["campos_con_label_asociado"] == ra["campos_formulario"] else 0,
             f"{ra['campos_con_label_asociado']} de {ra['campos_formulario']} campos con <label> asociado")
        set_("Valida campos obligatorios", 2 if ra["campos_obligatorios_con_required"] else 0,
             f"Envío vacío → '{ra['mensaje_tras_envio_vacio']}'")
        set_("Mensajes anunciados", 2 if ra["region_aria_live_en_toasts"] else 0,
             "Contenedor de toasts " + ("con" if ra["region_aria_live_en_toasts"] else "sin") + " aria-live")
        set_("foco pasa al modal", 2 if ra["foco_dentro_del_modal"] else 1,
             "Esc cierra el modal; el foco " + ("pasa al modal" if ra["foco_dentro_del_modal"]
                                               else "queda en la página de fondo"))
        set_("nombre accesible", 2 if ra["botones_icono_sin_aria_label"] == 0 else 1,
             f"{ra['botones_icono_sin_aria_label']} de {ra['botones_icono_total']} "
             "botones de icono sin aria-label (solo 'title')")
        set_("sin desplazamiento horizontal", 0 if ra["scroll_horizontal_movil"] else 2,
             "Sin scroll horizontal a 390 px" if not ra["scroll_horizontal_movil"] else "Hay scroll horizontal")
    return df


def resumen(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("subcaracteristica", sort=False)["puntaje"]
    r = pd.DataFrame({"criterios": g.count(), "obtenido": g.sum(), "maximo": g.count() * 2})
    r["cumplimiento_%"] = (100 * r["obtenido"] / r["maximo"]).round(1)
    r["nivel"] = pd.cut(r["cumplimiento_%"], [-1, 50, 75, 100],
                        labels=["Insuficiente", "Aceptable", "Bueno"])
    return r


def graficar(r: pd.DataFrame, total: float, ruta: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colores = ["#c0392b" if v <= 50 else "#b9770b" if v <= 75 else "#1f8a52"
               for v in r["cumplimiento_%"]]
    ax.barh(r.index[::-1], r["cumplimiento_%"][::-1], color=colores[::-1])
    for i, v in enumerate(r["cumplimiento_%"][::-1]):
        ax.text(v + 1, i, f"{v:.0f} %", va="center", fontsize=9)
    ax.axvline(total, ls="--", color="#475569", lw=1)
    ax.text(total + 1, len(r) - 0.4, f"Global {total:.0f} %", fontsize=8.5, color="#475569")
    ax.set_xlim(0, 110)
    ax.set_xlabel("% de cumplimiento")
    ax.set_title("ISO/IEC 25010:2023 · Capacidad de interacción — Módulo de Logística (SIGDN)",
                 fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontend", help="ruta a index.html del front-end SIGDN")
    args = ap.parse_args()
    os.makedirs(SALIDA, exist_ok=True)

    auto = None
    if args.frontend:
        css = os.path.join(os.path.dirname(args.frontend), "css", "styles.css")
        tc = pruebas_contraste(css)
        tc.to_csv(os.path.join(SALIDA, "contraste_wcag.csv"), index=False)
        print("Contraste de color (WCAG 2.1):\n", tc.to_string(index=False), "\n")
        try:
            auto = pruebas_navegador(args.frontend)
            print("Pruebas automáticas en navegador:")
            for k, v in auto.items():
                print(f"  {k:38s}: {v}")
        except Exception as exc:
            print(f"[aviso] Pruebas de navegador omitidas ({exc}). "
                  "Instale con: pip install playwright && playwright install chromium")

    df = evaluar(auto)
    r = resumen(df)
    total = 100 * df["puntaje"].sum() / (2 * len(df))
    df.to_csv(os.path.join(SALIDA, "criterios_iso25010.csv"), index=False)
    r.to_csv(os.path.join(SALIDA, "resumen_iso25010.csv"))
    graficar(r, total, os.path.join(SALIDA, "fig_iso25010.png"))
    print("\nResumen por subcaracterística:\n", r.to_string())
    print(f"\nCUMPLIMIENTO GLOBAL (capacidad de interacción): {total:.1f} %")


if __name__ == "__main__":
    main()
