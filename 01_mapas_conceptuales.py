# -*- coding: utf-8 -*-

import os
import shutil
import subprocess
import textwrap

SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mapas")

# Colores por nivel jerárquico (concepto central, ramas, detalles)
ESTILO_NIVEL = {
    0: dict(fillcolor="#1d4e89", fontcolor="white", fontsize="17", penwidth="0"),
    1: dict(fillcolor="#dbe8f6", fontcolor="#0f1b2d", fontsize="13", color="#1d4e89", penwidth="1.4"),
    2: dict(fillcolor="#ffffff", fontcolor="#0f1b2d", fontsize="11.5", color="#8aa4c4", penwidth="1"),
    3: dict(fillcolor="#f6f8fb", fontcolor="#334155", fontsize="10.5", color="#c3cfdd", penwidth="0.8"),
}

MAPA_COLLINS = ("Inteligencia artificial en la investigación de Sistemas de Información\n(Collins et al., 2021)", [
    ("se estudia mediante", "Revisión sistemática de literatura\n(guía de Okoli, 8 pasos)", [
        ("busca en", "AIS eLibrary, Scopus y Web of Science\n9 revistas de SI + congresos ICIS y ECIS", []),
        ("filtra", "1877 estudios → 98 primarios\n(2005-2020)", []),
        ("controla", "Amenazas a la validez\n(constructo, externa, interna, conclusión)", []),
    ]),
    ("responde RQ1:", "¿Cómo se define la IA?", [
        ("hallazgo", "54 de 98 estudios no la definen\n28 definiciones distintas", []),
        ("fuente más citada", "Russell y Norvig\n(\"Artificial Intelligence: A Modern Approach\")", []),
        ("definición recomendada", "Rai et al. (2019): capacidad de una máquina\npara percibir, razonar, aprender, interactuar,\nresolver problemas, decidir y crear", []),
    ]),
    ("responde RQ2:", "Estado actual de la IA en SI", [
        ("muestra", "Auge en 2019-2020\n(\"verano\" de la IA)", []),
        ("se publica en", "ICIS (41 estudios), ECIS (24)\nIJIM: revista con más estudios (14)", []),
        ("usa métodos", "44 cuantitativos · 31 cualitativos\n13 revisiones · 8 mixtos", []),
        ("aporta sobre todo", "Lecciones aprendidas (40) y métodos (26)\nfaltan modelos y herramientas", []),
        ("tipos de IA", "Aprendizaje automático (69) · sistemas expertos (11)\nPLN (6) · visión artificial (5) · robótica (3)", []),
    ]),
    ("responde RQ3:", "Valor de negocio de la IA\n(Davenport y Ronanki, 2018)", [
        ("el más frecuente", "Automatización de procesos\n(47-49 estudios)", []),
        ("le sigue", "Conocimiento cognitivo / analítica\n(32 estudios)", []),
        ("el menos frecuente", "Compromiso cognitivo con\nclientes y empleados (17 estudios)", []),
    ]),
    ("propone", "Agenda de investigación futura", [
        ("pregunta por", "Una definición de IA desde primeros principios", []),
        ("pide estudiar", "Impactos sociales, chatbots, robots de servicio\ny visión artificial", []),
        ("pide medir", "La eficacia de los enfoques de ML\ny el valor de los sistemas expertos híbridos", []),
    ]),
    ("concluye", "Se necesita conocimiento acumulativo:\ndefinir la IA usada, más estudios rigurosos\ny más modelos y herramientas", []),
])

MAPA_MANNAN = ("IA colaborativa en sistemas ERP\n(Mannan et al., 2025)", [
    ("se define como", "Colaboración IA-IA e IA-humano\ndentro del ERP", [
        ("supera a", "La automatización tradicional", []),
    ]),
    ("se investiga con", "Revisión sistemática (PRISMA)\n2020-2024", [
        ("selecciona", "783 registros → 127 publicaciones\nevaluadas con CASP", []),
    ]),
    ("se apoya en", "Tecnologías de IA", [
        ("incluye", "ML y Deep Learning\n(pronóstico de demanda, calidad con CNN >95 %,\nRL: −15 % makespan, VAE para anomalías)", []),
        ("incluye", "PLN: chatbots e interfaces conversacionales\n(−72 % tiempo de capacitación)", []),
        ("incluye", "Visión artificial\n(inventario con 99,2 % de exactitud)", []),
        ("incluye", "IoT, edge computing y gemelos digitales", []),
    ]),
    ("se integra mediante", "Arquitecturas de integración", [
        ("usa", "APIs REST/GraphQL y microservicios\n(76 % de casos exitosos)", []),
        ("usa", "Nube nativa: contenedores, Kubernetes,\nserverless orientado a eventos", []),
        ("usa", "Data mesh y data fabric", []),
    ]),
    ("se aplica en", "Eficiencia operativa", [
        ("mejora", "Cadena de suministro\n(reposición autónoma, proveedores)", []),
        ("mejora", "Finanzas\n(detección de fraude, flujo de caja)", []),
        ("mejora", "Manufactura\n(mantenimiento predictivo: −30 a 45 % paradas)", []),
    ]),
    ("impulsa", "Sostenibilidad", [
        ("permite", "Huella de carbono: alcances 1, 2 y 3\n(94 % de precisión; −18 % energía)", []),
        ("permite", "Economía circular y reportes ESG", []),
    ]),
    ("enfrenta", "Desafíos de implementación", [
        ("técnicos", "Calidad de datos (87 %), integración (76 %),\nseguridad y privacidad (72 %)", []),
        ("organizacionales", "Brecha de habilidades, rediseño de\nprocesos y gestión del cambio", []),
        ("éticos", "Sesgo, transparencia y responsabilidad", []),
    ]),
    ("orienta hacia", "Investigación futura", [
        ("prioriza", "Aprendizaje federado · IA explicable (XAI)\nIA causal · trabajo en equipo humano-IA", []),
    ]),
    ("busca", "Crecimiento estratégico y\ntriple resultado: personas, planeta y ganancias", []),
])

MAPA_RUIZ = ("IA en la evaluación y acreditación universitaria\n(Ruiz Muñoz et al., 2024)", [
    ("responde a", "Problemas de los procesos tradicionales", [
        ("son", "Largos, costosos, con alta carga de trabajo\ny riesgo de subjetividad e inconsistencia", []),
    ]),
    ("persigue", "Objetivo: optimizar eficiencia,\nobjetividad y precisión del aseguramiento de la calidad", []),
    ("se estudia con", "Metodología mixta\n(exploratoria-descriptiva secuencial)", [
        ("fase 1", "Análisis documental\n(Scopus, WoS, ERIC, Google Scholar)", []),
        ("fase 2", "Casos múltiples: 25 instituciones\n(10 Europa, 8 Norteamérica, 5 Asia, 2 Latinoamérica)", []),
        ("fase 3", "75 entrevistas · 500 cuestionarios\nobservación sistemática (α > 0,85)", []),
    ]),
    ("emplea", "Tecnologías de IA", [
        ("como", "PLN para informes de autoevaluación\naprendizaje profundo y análisis predictivo", []),
        ("como", "Sistemas adaptativos, IoT,\nblockchain y realidad virtual/aumentada", []),
    ]),
    ("obtiene", "Resultados", [
        ("reduce", "Tiempo total: 151,8 → 49,6 días (−67,3 %)\nhoras-persona −73,1 % · personal −58,3 %", []),
        ("mejora", "Consistencia +45,3 % · objetividad +38,7 %\ntrazabilidad +62,4 % · ROI > 240 %", []),
    ]),
    ("enfrenta", "Desafíos", [
        ("como", "Resistencia inicial (45 %) · integración técnica (38 %)\ncapacitación: +140 % de tiempo", []),
    ]),
    ("exige", "Ética y transparencia", [
        ("mediante", "Privacidad de datos, equidad algorítmica,\nIA explicable y juicio humano final", []),
    ]),
    ("concluye", "La IA moderniza la acreditación y apoya\nla mejora continua de la calidad educativa", []),
])

MAPAS = {
    "mapa1_collins_2021_ia_en_si": MAPA_COLLINS,
    "mapa2_mannan_2025_ia_colaborativa_erp": MAPA_MANNAN,
    "mapa3_ruiz_2024_ia_acreditacion": MAPA_RUIZ,
}



def escapar(texto: str) -> str:
    """Escapa comillas y convierte saltos de línea al formato de Graphviz."""
    return texto.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def a_dot(central: str, ramas: list) -> str:
    """Convierte la estructura (central, ramas) en un grafo DOT.
    Los conceptos son cajas redondeadas; las palabras de enlace son las
    etiquetas de las flechas (proposiciones del mapa conceptual)."""
    lineas = [
        "digraph G {",
        '  graph [rankdir=LR, splines=true, nodesep=0.22, ranksep=0.55, '
        'pad=0.3, bgcolor="white", fontname="DejaVu Sans"];',
        '  node  [shape=box, style="rounded,filled", fontname="DejaVu Sans", margin="0.18,0.08"];',
        '  edge  [fontname="DejaVu Sans", fontsize=10, color="#64748b", '
        'fontcolor="#1d4e89", arrowsize=0.7];',
    ]
    contador = [0]

    def nodo(texto: str, nivel: int) -> str:
        contador[0] += 1
        nid = f"n{contador[0]}"
        attrs = ", ".join(f'{k}="{v}"' for k, v in ESTILO_NIVEL[min(nivel, 3)].items())
        lineas.append(f'  {nid} [label="{escapar(texto)}", {attrs}];')
        return nid

    def recorrer(padre: str, hijos: list, nivel: int) -> None:
        for enlace, concepto, nietos in hijos:
            hijo = nodo(concepto, nivel)
            lineas.append(f'  {padre} -> {hijo} [label="{escapar(enlace)}"];')
            recorrer(hijo, nietos, nivel + 1)

    raiz = nodo(central, 0)
    recorrer(raiz, ramas, 1)
    lineas.append("}")
    return "\n".join(lineas)


def renderizar(nombre: str, dot: str) -> None:
    """Guarda el .dot y lo convierte a PNG (alta resolución) y SVG."""
    ruta_dot = os.path.join(SALIDA, f"{nombre}.dot")
    with open(ruta_dot, "w", encoding="utf-8") as f:
        f.write(dot)
    if not shutil.which("dot"):
        print(f"  [aviso] Graphviz no instalado: solo se guardó {ruta_dot}")
        return
    for fmt, extra in (("png", ["-Gdpi=170"]), ("svg", [])):
        subprocess.run(["dot", f"-T{fmt}", *extra, ruta_dot, "-o",
                        os.path.join(SALIDA, f"{nombre}.{fmt}")], check=True)
    print(f"  ✓ {nombre}.png / .svg")


def main() -> None:
    os.makedirs(SALIDA, exist_ok=True)
    print("Generando mapas conceptuales en", SALIDA)
    for nombre, (central, ramas) in MAPAS.items():
        renderizar(nombre, a_dot(central, ramas))
        n = 1 + sum(1 + len(h[2]) for h in ramas)
        print(textwrap.indent(f"conceptos: {n} · ramas principales: {len(ramas)}", "    "))


if __name__ == "__main__":
    main()
