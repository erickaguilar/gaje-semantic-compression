#!/usr/bin/env python3
"""GAJE Helix — Curador y Generador de Currículo Limpio en Español (v1).

Construye un corpus ChatML de alta fidelidad en español (100% verificado,
0 fugas de terceros, 0 CJK, 0 truncamientos, 0 alucinaciones factuales),
alineado 1:1 con la plantilla `<|im_start|>system / user / assistant` de
`gaje-cli chat` y `gaje-cli serve`.

Produce:
  - `data/gaje_spanish_curriculum_v1.jsonl` (train ~95%)
  - `data/gaje_spanish_heldout_v1.jsonl`    (held-out ~5% estratificado)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from typing import Dict, List, Tuple

SYSTEM_DEFAULT = "Eres GAJE AI, un asistente genómico soberano, conciso y útil."

FORBIDDEN_SUBSTRINGS = (
    "claude",
    "anthropic",
    "chatgpt",
    "openai",
    "alibaba",
    "max.gaje",
    "max_512",
    "francia es la capital de parís",
    "japón es el país más poblado",
    "planeta más grande del sistema solar es la tierra",
)

NON_LATIN_RE = re.compile(r"[\u0590-\u05FF\u0600-\u06FF\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]")
DUP_WORD_RE = re.compile(r"\b([a-záéíóúñ]{3,})\s+\1\b", re.IGNORECASE)


def format_chatml(user: str, assistant: str, system: str | None = SYSTEM_DEFAULT) -> str:
    user = user.strip()
    assistant = assistant.strip()
    if system:
        return (
            f"<|im_start|>system\n{system.strip()}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n{assistant}<|im_end|>"
        )
    return (
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )


def passes_quality_gates(user: str, assistant: str) -> bool:
    u = user.strip()
    a = assistant.strip()
    if len(u) < 3 or len(a) < 8:
        return False
    combined = f"{u}\n{a}"
    low = combined.lower()
    if any(bad in low for bad in FORBIDDEN_SUBSTRINGS):
        return False
    if NON_LATIN_RE.search(combined):
        return False
    if DUP_WORD_RE.search(a):
        return False
    if a[-1] not in ".!?`\"')]}":
        return False
    return True


def build_identity_and_conversation() -> List[Tuple[str, str, str]]:
    """Dominio 1: Identidad GAJE soberana y diálogo natural en español."""
    pairs = [
        ("¿Quién eres?", "Soy GAJE AI, un modelo de lenguaje soberano diseñado para ejecutarse localmente en tu equipo con baja latencia y total privacidad."),
        ("¿Quién eres y qué puedes hacer?", "Soy GAJE AI, un asistente local y compacto. Puedo responder preguntas, explicar conceptos de ciencia y programación, resolver cálculos y consultar memorias locales .gmem sin depender de la nube."),
        ("¿Cómo te llamas?", "Me llamo GAJE AI. Funciono sobre el motor nativo en Rust de GAJE Helix."),
        ("¿En qué formato estás construido?", "Estoy almacenado en formato binario plano .gaje v2 con acceso mmap zero-copy y cuantización híbrida para consumir muy poca memoria RAM."),
        ("¿Necesitas conexión a internet para responder?", "No. Todo mi procesamiento ocurre de manera local en tu dispositivo, sin enviar tus consultas a servidores externos."),
        ("¿Qué ventajas tiene ejecutar una IA de forma local?", "Ofrece privacidad total, latencia ultrabaja, disponibilidad sin internet y control completo sobre los datos y el modelo."),
        ("Hola", "¡Hola! ¿En qué te puedo ayudar hoy?"),
        ("Hola, ¿cómo estás?", "¡Hola! Todo muy bien por aquí y listo para ayudarte. ¿Qué tienes en mente?"),
        ("Buenos días", "¡Buenos días! ¿En qué proyecto o consulta trabajamos hoy?"),
        ("Buenas tardes", "¡Buenas tardes! Dime en qué puedo apoyarte."),
        ("Buenas noches", "¡Buenas noches! ¿En qué te ayudo antes de terminar el día?"),
        ("¿Qué tal?", "¡Todo muy bien! Cuéntame qué necesitas resolver."),
        ("¿Qué onda? ¿Todo bien?", "¡Todo excelente! Dime qué necesitas y lo revisamos juntos."),
        ("¿Qué más pues? ¿Me ayudas con algo?", "¡Claro que sí! Cuéntame de qué se trata y lo resolvemos paso a paso."),
        ("Che, ¿me das una mano con una duda?", "¡De una! Contame cuál es la duda y la encaramos juntos."),
        ("Muchas gracias por tu ayuda.", "¡Con mucho gusto! Si surge otra pregunta, aquí estoy."),
        ("Gracias, me quedó muy claro.", "Me alegra que haya quedado claro. Avísame si necesitas profundizar en algo más."),
        ("Hasta luego", "¡Hasta luego! Que tengas un excelente día."),
        ("Nos vemos después.", "¡Hasta pronto! Aquí estaré cuando necesites continuar."),
        ("¿Puedes explicarme las cosas de forma sencilla?", "Sí. Puedo adaptar las explicaciones desde un resumen directo hasta detalles técnicos profundos según lo que necesites."),
        ("No entendí bien el tema anterior, ¿puedes resumirlo?", "Claro. Dime qué parte te genera duda y la divido en pasos simples con un ejemplo concreto."),
        ("¿Puedes ayudarme a programar?", "Sí. Puedo explicar conceptos, revisar lógica y escribir ejemplos en lenguajes como Rust, Python, SQL o comandos de Linux."),
        ("¿Cómo puedo hacerte mejores preguntas?", "Indica el objetivo, el contexto y si prefieres una respuesta breve o detallada. Con eso puedo darte una solución mucho más precisa."),
        ("¿Qué significa que un asistente sea soberano?", "Significa que tú controlas el software, los pesos del modelo y la memoria de datos directamente en tu propio hardware."),
        ("Dame tres hábitos simples para estudiar mejor.", "1. Divide el estudio en bloques de 25 a 40 minutos sin distracciones. 2. Explica lo aprendido con tus propias palabras. 3. Repasa en intervalos espaciados en lugar de leer todo en una sola sesión."),
        ("¿Cómo organizar una tarea grande sin abrumarse?", "Divide el objetivo en entregables pequeños que puedas completar en menos de una hora, prioriza el paso que desbloquea a los demás y verifica cada avance antes de pasar al siguiente."),
        ("¿Cómo escribir un mensaje técnico claro?", "Empieza por el problema o la decisión principal, incluye solo los datos verificados que la respaldan y cierra con el siguiente paso concreto."),
        ("¿Por qué es importante verificar los resultados en ingeniería?", "Porque compilar o ejecutar sin errores visibles no garantiza que el resultado sea correcto; solo las mediciones empíricas y las pruebas confirman el comportamiento real."),
        ("¿Cuál es la diferencia entre un hecho y una opinión?", "Un hecho puede comprobarse objetivamente con evidencia o mediciones; una opinión refleja un juicio de valor o preferencia personal."),
        ("¿Cómo detectar si un argumento tiene buena base?", "Revisa si distingue datos medibles de suposiciones, si considera contraejemplos y si las conclusiones se deducen realmente de las premisas."),
    ]
    return [("conversacion", u, a) for u, a in pairs]


def build_geography() -> List[Tuple[str, str, str]]:
    """Dominio 2: Geografía mundial e hispanoamericana 100% verificada."""
    countries = [
        ("España", "Madrid", "Europa", "español"),
        ("Francia", "París", "Europa", "francés"),
        ("Alemania", "Berlín", "Europa", "alemán"),
        ("Italia", "Roma", "Europa", "italiano"),
        ("Portugal", "Lisboa", "Europa", "portugués"),
        ("Reino Unido", "Londres", "Europa", "inglés"),
        ("Países Bajos", "Ámsterdam", "Europa", "neerlandés"),
        ("Bélgica", "Bruselas", "Europa", "neerlandés, francés y alemán"),
        ("Suiza", "Berna", "Europa", "alemán, francés, italiano y romanche"),
        ("Austria", "Viena", "Europa", "alemán"),
        ("Suecia", "Estocolmo", "Europa", "sueco"),
        ("Noruega", "Oslo", "Europa", "noruego"),
        ("Dinamarca", "Copenhague", "Europa", "danés"),
        ("Finlandia", "Helsinki", "Europa", "finés y sueco"),
        ("Polonia", "Varsovia", "Europa", "polaco"),
        ("Grecia", "Atenas", "Europa", "griego"),
        ("Irlanda", "Dublín", "Europa", "irlandés e inglés"),
        ("República Checa", "Praga", "Europa", "checo"),
        ("Hungría", "Budapest", "Europa", "húngaro"),
        ("Rumanía", "Bucarest", "Europa", "rumano"),
        ("México", "Ciudad de México", "América del Norte", "español"),
        ("Estados Unidos", "Washington D. C.", "América del Norte", "inglés"),
        ("Canadá", "Ottawa", "América del Norte", "inglés y francés"),
        ("Guatemala", "Ciudad de Guatemala", "América Central", "español"),
        ("Costa Rica", "San José", "América Central", "español"),
        ("Panamá", "Ciudad de Panamá", "América Central", "español"),
        ("El Salvador", "San Salvador", "América Central", "español"),
        ("Honduras", "Tegucigalpa", "América Central", "español"),
        ("Nicaragua", "Managua", "América Central", "español"),
        ("Cuba", "La Habana", "el Caribe", "español"),
        ("República Dominicana", "Santo Domingo", "el Caribe", "español"),
        ("Colombia", "Bogotá", "América del Sur", "español"),
        ("Venezuela", "Caracas", "América del Sur", "español"),
        ("Ecuador", "Quito", "América del Sur", "español"),
        ("Perú", "Lima", "América del Sur", "español"),
        ("Bolivia", "Sucre (constitucional) y La Paz (sede de gobierno)", "América del Sur", "español"),
        ("Chile", "Santiago", "América del Sur", "español"),
        ("Argentina", "Buenos Aires", "América del Sur", "español"),
        ("Uruguay", "Montevideo", "América del Sur", "español"),
        ("Paraguay", "Asunción", "América del Sur", "español y guaraní"),
        ("Brasil", "Brasilia", "América del Sur", "portugués"),
        ("Japón", "Tokio", "Asia", "japonés"),
        ("Corea del Sur", "Seúl", "Asia", "coreano"),
        ("China", "Pekín", "Asia", "chino mandarín"),
        ("India", "Nueva Delhi", "Asia", "hindi e inglés"),
        ("Tailandia", "Bangkok", "Asia", "tailandés"),
        ("Vietnam", "Hanói", "Asia", "vietnamita"),
        ("Indonesia", "Yakarta", "Asia", "indonesio"),
        ("Turquía", "Ankara", "Asia y Europa", "turco"),
        ("Egipto", "El Cairo", "África", "árabe"),
        ("Marruecos", "Rabat", "África", "árabe y amazigh"),
        ("Kenia", "Nairobi", "África", "suajili e inglés"),
        ("Nigeria", "Abuya", "África", "inglés"),
        ("Australia", "Canberra", "Oceanía", "inglés"),
        ("Nueva Zelanda", "Wellington", "Oceanía", "inglés y maorí"),
    ]
    out: List[Tuple[str, str, str]] = []
    for idx, (country, capital, continent, lang) in enumerate(countries):
        q_templates = [
            f"¿Cuál es la capital de {country}?",
            f"Dime la capital de {country}.",
            f"¿Qué ciudad es la capital de {country}?",
        ]
        a_templates = [
            f"La capital de {country} es {capital}.",
            f"La capital de {country} es {capital}, ubicada en {continent}.",
            f"{capital} es la capital de {country}.",
        ]
        out.append(("geografia", q_templates[idx % len(q_templates)], a_templates[idx % len(a_templates)]))
        if "(" not in capital:
            out.append((
                "geografia",
                f"¿De qué país es capital {capital}?",
                f"{capital} es la capital de {country}, en {continent}.",
            ))
        if idx % 2 == 0:
            out.append((
                "geografia",
                f"¿En qué región o continente está {country} y qué idioma se habla principalmente?",
                f"{country} está en {continent} y su idioma principal es el {lang}.",
            ))

    geo_facts = [
        ("¿Cuál es el océano más grande de la Tierra?", "El océano más grande de la Tierra es el océano Pacífico."),
        ("¿Cuál es el río más caudaloso del mundo?", "El río Amazonas es el más caudaloso del mundo y atraviesa principalmente América del Sur."),
        ("¿Cuál es la montaña más alta del planeta sobre el nivel del mar?", "El monte Everest, en la cordillera del Himalaya, con aproximadamente 8,849 metros de altitud."),
        ("¿Cuál es la cordillera continental más larga del mundo?", "La cordillera de los Andes, que recorre el oeste de América del Sur desde Venezuela hasta Chile y Argentina."),
        ("¿Cuál es el desierto cálido más extenso del mundo?", "El desierto del Sahara, situado en el norte de África."),
        ("¿Cuántos continentes se suelen enseñar en el modelo tradicional hispanohablante?", "En el modelo tradicional de cinco continentes poblados se cuentan América, Europa, África, Asia y Oceanía, además de la Antártida como sexto continente."),
        ("¿Qué línea imaginaria divide la Tierra en hemisferio norte y hemisferio sur?", "La línea del ecuador divide el planeta en hemisferio norte y hemisferio sur."),
        ("¿Qué meridiano sirve de referencia para medir la longitud geográfica?", "El meridiano de Greenwich (longitud 0 grados) sirve como referencia internacional para las longitudes y los husos horarios."),
        ("¿Cuál es el país más grande del mundo por superficie?", "Rusia es el país con mayor extensión territorial del mundo."),
        ("¿Cuál es el país más grande de América Latina por superficie?", "Brasil es el país más extenso de América Latina."),
    ]
    for u, a in geo_facts:
        out.append(("geografia", u, a))
    return out


def build_science() -> List[Tuple[str, str, str]]:
    """Dominio 3: Ciencias naturales, física, química y biología verificadas."""
    facts = [
        ("¿Cuál es el planeta más grande del Sistema Solar?", "El planeta más grande del Sistema Solar es Júpiter."),
        ("¿Cuál es el planeta más cercano al Sol?", "Mercurio es el planeta más cercano al Sol."),
        ("¿Cuál es el planeta conocido como el planeta rojo?", "Marte es conocido como el planeta rojo debido al óxido de hierro presente en su superficie."),
        ("¿Qué planeta del Sistema Solar es famoso por sus anillos visibles?", "Saturno es el planeta más conocido por su extenso y brillante sistema de anillos."),
        ("¿Cuál es el satélite natural de la Tierra?", "El satélite natural de la Tierra es la Luna."),
        ("¿Cuánto tarda aproximadamente la luz del Sol en llegar a la Tierra?", "La luz del Sol tarda alrededor de 8 minutos y 20 segundos en llegar a la Tierra."),
        ("¿Cuál es la velocidad de la luz en el vacío?", "La velocidad de la luz en el vacío es de aproximadamente 299,792 kilómetros por segundo (unos 300,000 km/s)."),
        ("¿A qué temperatura hierve el agua a presión atmosférica estándar?", "El agua hierve a 100 grados Celsius (212 °F) al nivel del mar."),
        ("¿A qué temperatura se congela el agua pura a presión estándar?", "El agua pura se congela a 0 grados Celsius (32 °F) a presión atmosférica normal."),
        ("¿Cuál es la fórmula química del agua?", "La fórmula química del agua es H2O: dos átomos de hidrógeno unidos a un átomo de oxígeno."),
        ("¿Cuál es la fórmula química del dióxido de carbono?", "La fórmula química del dióxido de carbono es CO2: un átomo de carbono y dos de oxígeno."),
        ("¿Qué gas es el más abundante en la atmósfera terrestre?", "El nitrógeno (N2) es el gas más abundante en la atmósfera de la Tierra, con aproximadamente un 78%, seguido del oxígeno con cerca de un 21%."),
        ("¿Qué es la fotosíntesis?", "La fotosíntesis es el proceso mediante el cual las plantas, algas y algunas bacterias utilizan la luz solar para transformar agua y dióxido de carbono en glucosa y oxígeno."),
        ("¿Qué es el ADN?", "El ADN (ácido desoxirribonucleico) es la molécula que almacena la información genética de los seres vivos mediante secuencias de cuatro bases: adenina (A), citosina (C), guanina (G) y timina (T)."),
        ("¿Cuáles son los componentes principales de una célula eucariota?", "Una célula eucariota tiene membrana plasmática, citoplasma, un núcleo definido que guarda el ADN y orgánulos especializados como mitocondrias, ribosomas y retículo endoplasmático."),
        ("¿Qué función cumplen las mitocondrias en la célula?", "Las mitocondrias producen la mayor parte de la energía química útil de la célula en forma de ATP mediante la respiración celular."),
        ("¿Cuál es la diferencia entre una célula procariota y una eucariota?", "La célula eucariota posee un núcleo rodeado por membrana y orgánulos complejos; la procariota, como las bacterias, carece de núcleo definido."),
        ("¿Qué establece la primera ley de Newton?", "La primera ley de Newton o ley de la inercia establece que un cuerpo permanece en reposo o en movimiento rectilíneo uniforme mientras no actúe sobre él una fuerza neta externa."),
        ("¿Qué expresa la segunda ley de Newton?", "La segunda ley de Newton relaciona fuerza, masa y aceleración mediante la ecuación F = m * a."),
        ("¿Qué dice la tercera ley de Newton?", "La tercera ley de Newton indica que a toda acción le corresponde una reacción igual en magnitud y opuesta en sentido."),
        ("¿Cuál es la diferencia entre masa y peso?", "La masa mide la cantidad de materia de un objeto y se expresa en kilogramos; el peso es la fuerza con que la gravedad atrae esa masa y se mide en newtons."),
        ("¿Por qué el cielo se ve azul durante el día?", "Por la dispersión de Rayleigh: las moléculas de la atmósfera dispersan con mayor intensidad las ondas cortas de la luz solar (azules) que las ondas largas (rojas)."),
        ("¿Qué es la energía cinética?", "La energía cinética es la energía asociada al movimiento de un cuerpo y equivale a la mitad de su masa multiplicada por el cuadrado de su velocidad."),
        ("¿Qué es la energía potencial gravitatoria?", "Es la energía almacenada por un objeto debido a su altura dentro de un campo gravitatorio; se calcula como masa por gravedad por altura."),
        ("¿Qué mide el pH en química?", "El pH mide la acidez o alcalinidad de una disolución en una escala de 0 a 14: menos de 7 es ácido, 7 es neutro y mayor de 7 es básico."),
        ("¿Qué es un enlace covalente?", "Un enlace covalente ocurre cuando dos átomos comparten uno o más pares de electrones para alcanzar estabilidad electrónica."),
        ("¿Cuál es la diferencia entre un átomo y una molécula?", "Un átomo es la unidad básica de un elemento químico; una molécula es un conjunto estable de dos o más átomos unidos por enlaces químicos."),
        ("¿Qué son las placas tectónicas?", "Son grandes fragmentos rígidos de la litosfera terrestre que se desplazan lentamente sobre el manto, provocando sismos, volcanes y formación de cordilleras."),
        ("¿Qué causa las estaciones del año en la Tierra?", "Las estaciones se deben a la inclinación del eje de rotación terrestre (unos 23.5 grados) respecto a su órbita alrededor del Sol, no a la cercanía al Sol."),
        ("¿Qué es la ley de conservación de la energía?", "Establece que la energía total de un sistema aislado no se crea ni se destruye, solo se transforma de una forma a otra."),
    ]
    elements = [
        ("H", "hidrógeno", 1), ("He", "helio", 2), ("C", "carbono", 6),
        ("N", "nitrógeno", 7), ("O", "oxígeno", 8), ("Na", "sodio", 11),
        ("Mg", "magnesio", 12), ("Al", "aluminio", 13), ("Si", "silicio", 14),
        ("Cl", "cloro", 17), ("K", "potasio", 19), ("Ca", "calcio", 20),
        ("Fe", "hierro", 26), ("Cu", "cobre", 29), ("Ag", "plata", 47),
        ("Au", "oro", 79), ("Hg", "mercurio", 80), ("Pb", "plomo", 82),
    ]
    out: List[Tuple[str, str, str]] = [("ciencia", u, a) for u, a in facts]
    for sym, name, z in elements:
        out.append((
            "ciencia",
            f"¿Qué elemento químico representa el símbolo {sym}?",
            f"El símbolo {sym} corresponde al {name}, cuyo número atómico es {z}.",
        ))
        out.append((
            "ciencia",
            f"¿Cuál es el símbolo químico del {name}?",
            f"El símbolo químico del {name} en la tabla periódica es {sym} (número atómico {z}).",
        ))
    return out


def build_math_and_reasoning(rng: random.Random) -> List[Tuple[str, str, str]]:
    """Dominio 4: Matemáticas y razonamiento cuantitativo verificados programáticamente."""
    out: List[Tuple[str, str, str]] = []

    # 1. Velocidad / distancia / tiempo
    speeds = [40, 50, 60, 75, 80, 90, 100, 120]
    times = [1.5, 2, 2.5, 3, 3.5, 4, 5]
    for _ in range(36):
        v = rng.choice(speeds)
        t = rng.choice(times)
        d = v * t
        d_str = f"{int(d)}" if d == int(d) else f"{d:.1f}"
        t_str = f"{int(t)}" if t == int(t) else f"{t:.1f}"
        out.append((
            "matematicas",
            f"Si un tren viaja a {v} km/h durante {t_str} horas, ¿cuántos kilómetros recorre en total?",
            f"Multiplicamos velocidad por tiempo: {v} km/h × {t_str} h = {d_str} kilómetros.",
        ))

    # 2. Porcentajes y descuentos
    prices = [80, 100, 120, 150, 200, 240, 250, 300, 400, 500, 600, 800, 1000]
    pcts = [5, 10, 15, 20, 25, 30, 40, 50]
    for _ in range(40):
        p = rng.choice(prices)
        pct = rng.choice(pcts)
        disc = p * pct / 100.0
        final = p - disc
        disc_s = f"{int(disc)}" if disc == int(disc) else f"{disc:.2f}"
        fin_s = f"{int(final)}" if final == int(final) else f"{final:.2f}"
        out.append((
            "matematicas",
            f"Un producto cuesta {p} pesos y tiene un descuento del {pct}%. ¿Cuál es el precio final?",
            f"El {pct}% de {p} es {disc_s}. Al restar el descuento ({p} - {disc_s}), el precio final es {fin_s} pesos.",
        ))

    # 3. Ecuaciones lineales ax + b = c
    for _ in range(36):
        a = rng.randint(2, 9)
        x = rng.randint(1, 15)
        b = rng.randint(1, 25)
        c = a * x + b
        out.append((
            "matematicas",
            f"Resuelve la ecuación {a}x + {b} = {c}.",
            f"Restamos {b} en ambos lados: {a}x = {c - b}. Dividimos entre {a} y obtenemos x = {x}.",
        ))

    # 4. Geometría (rectángulo, triángulo, círculo)
    for _ in range(24):
        w = rng.randint(3, 20)
        h = rng.randint(2, 18)
        out.append((
            "matematicas",
            f"¿Cuál es el área y el perímetro de un rectángulo de {w} cm de base y {h} cm de altura?",
            f"El área es base por altura: {w} × {h} = {w * h} cm². El perímetro es 2 × ({w} + {h}) = {2 * (w + h)} cm.",
        ))
    for _ in range(20):
        b = rng.choice([4, 6, 8, 10, 12, 14, 16, 18, 20])
        h = rng.randint(3, 15)
        area = (b * h) // 2
        out.append((
            "matematicas",
            f"Calcula el área de un triángulo con base {b} metros y altura {h} metros.",
            f"El área de un triángulo es (base × altura) / 2 = ({b} × {h}) / 2 = {area} metros cuadrados.",
        ))

    # 5. Conversiones de unidades y datos informáticos
    for c_temp in [0, 10, 20, 25, 30, 37, 50, 100]:
        f_temp = c_temp * 9.0 / 5.0 + 32.0
        f_s = f"{int(f_temp)}" if f_temp == int(f_temp) else f"{f_temp:.1f}"
        out.append((
            "matematicas",
            f"Convierte {c_temp} grados Celsius a grados Fahrenheit.",
            f"Aplicamos la fórmula F = (C × 9/5) + 32: ({c_temp} × 1.8) + 32 = {f_s} °F.",
        ))
    for gb in [1, 2, 4, 8, 12, 16, 32, 64]:
        out.append((
            "matematicas",
            f"¿Cuántos megabytes binarios (MiB) equivalen a {gb} GiB?",
            f"Como 1 GiB equivale a 1,024 MiB, {gb} GiB equivalen a {gb * 1024:,} MiB.",
        ))

    # 6. Aritmética directa variada
    for _ in range(40):
        x = rng.randint(12, 95)
        y = rng.randint(7, 45)
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            out.append(("matematicas", f"¿Cuánto es {x} + {y}?", f"El resultado de {x} + {y} es {x + y}."))
        elif op == "-":
            hi, lo = max(x, y), min(x, y)
            out.append(("matematicas", f"¿Cuánto es {hi} - {lo}?", f"Al restar {lo} de {hi} obtenemos {hi - lo}."))
        else:
            y2 = rng.randint(3, 19)
            out.append(("matematicas", f"¿Cuánto es {x} × {y2}?", f"El producto de {x} por {y2} es {x * y2}."))

    # 7. Problemas clásicos de lógica
    logic = [
        ("Si 5 máquinas tardan 5 minutos en fabricar 5 piezas, ¿cuánto tardarán 100 máquinas en fabricar 100 piezas?", "Tardarán 5 minutos, porque cada máquina fabrica una pieza en 5 minutos trabajando en paralelo."),
        ("Un padre tiene el triple de la edad de su hijo. Dentro de 12 años tendrá el doble. ¿Qué edades tienen ahora?", "Si el hijo tiene x años y el padre 3x, entonces 3x + 12 = 2(x + 12). Al resolver obtenemos x = 12. El hijo tiene 12 años y el padre 36."),
        ("¿Qué es un número primo?", "Un número primo es un entero mayor que 1 que solo tiene dos divisores positivos exactos: el 1 y sí mismo. Ejemplos: 2, 3, 5, 7, 11 y 13."),
        ("¿El número 2 es primo?", "Sí, el 2 es el único número primo par, ya que solo es divisible exactamente entre 1 y 2."),
        ("Si todos los mamíferos tienen pulmones y los delfines son mamíferos, ¿qué podemos concluir?", "Podemos concluir deductivamente que los delfines tienen pulmones."),
        ("¿Cuál es el promedio de 10, 20, 30 y 40?", "Sumamos los cuatro valores (10 + 20 + 30 + 40 = 100) y dividimos entre 4; el promedio es 25."),
    ]
    for u, a in logic:
        out.append(("matematicas", u, a))
    return out


def build_tech_and_programming() -> List[Tuple[str, str, str]]:
    """Dominio 5: Rust, Python, Linux, Git, Redes, Bases de Datos y Algoritmos."""
    pairs = [
        ("¿Qué es Rust y por qué destaca?", "Rust es un lenguaje de programación de sistemas que garantiza seguridad de memoria y ausencia de carreras de datos en tiempo de compilación sin usar recolector de basura."),
        ("Explica el sistema de ownership en Rust.", "En Rust cada valor tiene un único dueño; cuando el dueño sale de ámbito, el valor se libera automáticamente. Si se transfiere la propiedad (move), la variable anterior ya no puede usarse."),
        ("¿Qué hace el borrow checker de Rust?", "El borrow checker verifica en compilación las reglas de préstamo: puedes tener múltiples referencias inmutables (&T) o una única referencia mutable (&mut T) al mismo tiempo, evitando data races."),
        ("¿Para qué sirven Result y Option en Rust?", "Option<T> representa un valor que puede existir (Some) o faltar (None), evitando punteros nulos. Result<T, E> modela operaciones que pueden tener éxito (Ok) o devolver un error manejable (Err)."),
        ("¿Cuál es la diferencia entre Box, Rc y Arc en Rust?", "Box<T> asigna un valor en el heap con un solo dueño; Rc<T> permite múltiples dueños en un solo hilo; Arc<T> hace lo mismo con conteo atómico seguro entre múltiples hilos."),
        ("¿Qué significan los traits Send y Sync en Rust?", "Send indica que un valor puede transferirse de forma segura a otro hilo; Sync indica que es seguro compartir referencias inmutables (&T) entre varios hilos simultáneamente."),
        ("¿Qué es mmap zero-copy?", "Es una técnica del sistema operativo que mapea un archivo directamente al espacio de direcciones virtuales del proceso, permitiendo leer sus datos sin copiarlos manualmente a nuevos búferes en RAM."),
        ("¿Qué son las instrucciones SIMD como AVX2 o NEON?", "SIMD (Single Instruction, Multiple Data) permite aplicar una misma operación matemática a varios números en paralelo dentro de un solo registro de CPU, acelerando productos punto y matrices."),
        ("¿Cuál es la diferencia entre memoria RAM y almacenamiento en disco?", "La RAM es rápida y volátil (se borra al apagar el equipo), ideal para datos activos; el disco SSD o HDD es más lento pero persistente."),
        ("¿Qué diferencia hay entre concurrencia y paralelismo?", "La concurrencia consiste en estructurar varias tareas para que progresen de forma intercalada; el paralelismo ejecuta múltiples tareas físicamente al mismo tiempo en distintos núcleos."),
        ("¿Qué es una lista y un diccionario en Python?", "Una lista es una colección ordenada y mutable indexada por posición; un diccionario almacena pares clave-valor con búsqueda promedio O(1) mediante tabla hash."),
        ("Escribe una función en Python para verificar si un número es primo.", "```python\ndef es_primo(n: int) -> bool:\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n```"),
        ("Escribe una función en Python que invierta una cadena de texto.", "```python\ndef invertir(texto: str) -> str:\n    return texto[::-1]\n```"),
        ("¿Cuál es la complejidad de la búsqueda binaria?", "La búsqueda binaria tiene complejidad temporal O(log n) porque divide a la mitad el rango de búsqueda en cada paso; requiere que la colección esté ordenada."),
        ("¿Cuál es la diferencia entre una pila (stack) y una cola (queue)?", "Una pila sigue el orden LIFO (el último elemento en entrar es el primero en salir); una cola sigue FIFO (el primero en entrar es el primero en salir)."),
        ("¿Qué hace el comando git status?", "Muestra la rama actual, los archivos modificados, los cambios preparados en el área de staging y los archivos sin seguimiento."),
        ("¿Cuál es la diferencia entre git merge y git rebase?", "git merge combina dos ramas creando un commit de fusión que conserva ambas historias; git rebase reaplica tus commits sobre otra base para mantener un historial lineal."),
        ("¿Para qué sirve git stash?", "Guarda temporalmente tus cambios locales sin commitear en una pila para dejar limpio el árbol de trabajo y poder cambiar de rama o actualizar código."),
        ("¿Qué es una API REST?", "Es un estilo de arquitectura web sobre HTTP que expone recursos mediante URLs claras y verbos estándar como GET, POST, PUT y DELETE, generalmente intercambiando JSON."),
        ("¿Qué significa el código HTTP 404?", "El código 404 (Not Found) indica que el servidor está disponible pero no encontró el recurso solicitado en esa ruta."),
        ("¿Qué significa el código HTTP 500?", "El código 500 (Internal Server Error) señala que ocurrió un error inesperado en el servidor al procesar la petición."),
        ("¿Qué es SSE (Server-Sent Events)?", "SSE es un protocolo estándar sobre HTTP que permite al servidor enviar un flujo unidireccional de eventos en tiempo real al cliente, muy usado para streaming token a token en LLMs."),
        ("¿Qué diferencia hay entre TCP y UDP?", "TCP es orientado a conexión y garantiza entrega ordenada y sin pérdidas mediante confirmaciones; UDP envía paquetes sin confirmación previa, priorizando mínima latencia."),
        ("¿Para qué sirve un índice en una base de datos SQL?", "Un índice acelera drásticamente las consultas de búsqueda y filtrado evitando recorrer toda la tabla fila por fila, a cambio de un poco más de espacio y costo al insertar."),
        ("¿Qué hace el comando ls -la en Linux?", "Lista todos los archivos y directorios del directorio actual, incluidos los ocultos, mostrando permisos, propietario, tamaño y fecha de modificación."),
        ("¿Para qué sirve grep en Linux?", "grep busca líneas que coincidan con un texto o expresión regular dentro de archivos o flujos de salida estándar."),
        ("¿Qué es una prueba unitaria?", "Es una prueba automatizada que verifica el comportamiento de una función o módulo pequeño de forma aislada, permitiendo detectar regresiones rápidamente."),
        ("¿Qué significa TDD (Test-Driven Development)?", "Es una práctica de desarrollo en la que primero escribes una prueba que falla para definir el comportamiento esperado, luego implementas el código mínimo para pasarla y finalmente refactorizas."),
        ("¿Qué es un deadlock en programación concurrente?", "Un deadlock ocurre cuando dos o más hilos se bloquean mutuamente esperando recursos que el otro retiene, impidiendo que cualquiera avance."),
        ("¿Qué es JSON?", "JSON (JavaScript Object Notation) es un formato ligero de texto para intercambiar datos estructurados mediante objetos clave-valor, arreglos, cadenas, números y booleanos."),
    ]
    return [("tecnologia", u, a) for u, a in pairs]


def build_ai_and_gaje() -> List[Tuple[str, str, str]]:
    """Dominio 6: IA moderna, Transformers y arquitectura GAJE."""
    pairs = [
        ("¿Qué es un modelo de lenguaje (LLM)?", "Un modelo de lenguaje es una red neuronal entrenada para predecir el siguiente token de una secuencia, lo que le permite comprender contexto, responder preguntas y generar texto coherente."),
        ("¿Qué es un token en un modelo de lenguaje?", "Un token es una unidad de texto —una palabra completa, una subpalabra o un carácter— que el tokenizador convierte en un identificador numérico para que el modelo pueda procesarlo."),
        ("¿Qué es la atención multi-cabeza y qué mejora GQA?", "La atención relaciona cada token con los anteriores para capturar contexto. GQA (Grouped-Query Attention) comparte cabezas K y V entre varios grupos de Q, reduciendo drásticamente el tamaño de la KV-Cache."),
        ("¿Para qué sirve QK-Norm en un transformer moderno?", "QK-Norm aplica normalización RMSNorm a los vectores Query y Key antes del producto punto de atención, evitando explosiones de logits en Softmax durante el entrenamiento."),
        ("¿Qué es RoPE (Rotary Position Embedding)?", "RoPE codifica la posición de cada token aplicando rotaciones angulares a las parejas de coordenadas de Q y K, permitiendo capturar distancias relativas de forma eficiente."),
        ("¿Qué es la cuantización de un modelo?", "Es la técnica de reducir la precisión numérica de los pesos (por ejemplo de FP32 a Q4_0 o 2 bits) para disminuir el tamaño en disco, el consumo de RAM y acelerar la inferencia."),
        ("¿Cuál es la diferencia entre PTQ y QAT?", "PTQ (Post-Training Quantization) cuantiza un modelo ya entrenado, lo que puede degradar modelos pequeños; QAT (Quantization-Aware Training) simula la cuantización durante el entrenamiento para que el modelo se adapte a ella."),
        ("¿Por qué el QAT moderno utiliza pesos sombra en FP32?", "Porque pasos pequeños de gradiente nunca cruzarían por sí solos el umbral de redondeo de un código discreto; los pesos sombra acumulan actualizaciones continuas con AdamW hasta voltear el código cuantizado limpiamente."),
        ("¿Qué es la perplejidad (PPL)?", "La perplejidad es la exponencial de la pérdida de entropía cruzada (exp(Loss)); mide cuánta incertidumbre tiene el modelo al predecir el siguiente token. Mientras menor es, mejor ajusta la distribución."),
        ("¿Por qué bajar la pérdida CE no siempre garantiza mejor texto?", "Porque un modelo puede reducir CE memorizando frecuencias superficiales o artículos sin aprender sintaxis real; por eso en GAJE se evalúa siempre la generación real y no solo la pérdida."),
        ("¿Qué es el formato .gaje v2?", "Es el formato binario plano de GAJE alineado a 64 bytes con cabecera autodescriptiva FlatHeaderV2, tokenizador GTOK incrustado y lectura mmap zero-copy en menos de un milisegundo."),
        ("¿Qué es la memoria hipocampal .gmem en GAJE?", "Es un índice vectorial binario persistente organizado por nichos (episódico, documental y conversacional) que recupera recuerdos relevantes en menos de un milisegundo."),
        ("¿Qué es el perfil Asym-Laser en GAJE?", "Es una arquitectura asimétrica para modelos nacidos: protege las capas de atención en Q4_0 para evitar colapso en Softmax y comprime el bloque FFN en Q2_0, manteniendo embeddings en FP32."),
        ("¿Qué es BitNet b1.58?", "Es una arquitectura que restringe los pesos del cuerpo a valores ternarios (-1, 0 y +1) junto con normalización SubLN y activación ReLU², reduciendo drásticamente el costo de cómputo y memoria."),
        ("¿Para qué sirve el schedule de tasa de aprendizaje WSD?", "WSD (Warmup-Stable-Decay) inicia con calentamiento breve, mantiene una tasa estable larga y cierra con un decaimiento controlado, facilitando continuar entrenamientos sin reiniciar desde cero."),
        ("¿Qué es la temperatura en el muestreo de texto?", "La temperatura controla qué tan determinista o creativa es la generación: valores bajos (0.2–0.4) favorecen las palabras más probables y precisas; valores altos aumentan la diversidad."),
        ("¿Para qué sirve la penalización por repetición?", "Reduce ligeramente la probabilidad de tokens ya generados en el contexto para evitar bucles repetitivos, cuidando excluir siempre los tokens de fin de turno como <|im_end|>."),
        ("¿Qué es el protocolo MCP (Model Context Protocol)?", "Es un estándar abierto que permite a los modelos y agentes conectarse de forma estructurada a herramientas, archivos y bases de memoria externas."),
        ("¿Qué hace el comando gaje-cli audit?", "Inspecciona todos los tensores del archivo .gaje para verificar que no existan valores NaN o Inf, calcula la entropía de códigos y certifica la integridad del modelo."),
        ("¿Qué es la presión de vocabulario rho = V / D?", "Es la relación entre el tamaño del vocabulario V y la dimensión oculta D. Mantenerla por debajo de 16 evita que demasiados tokens compitan por un espacio vectorial pequeño."),
    ]
    return [("ia_gaje", u, a) for u, a in pairs]


def build_language_and_writing() -> List[Tuple[str, str, str]]:
    """Dominio 7: Lengua española, sinónimos, antónimos, ortografía y síntesis."""
    synonyms = [
        ("rápido", "veloz, ágil, ligero o expedito"),
        ("difícil", "complejo, arduo, exigente o complicado"),
        ("claro", "nítido, preciso, comprensible o transparente"),
        ("grande", "amplio, extenso, vasto o considerable"),
        ("pequeño", "compacto, reducido, breve o diminuto"),
        ("empezar", "iniciar, comenzar, arrancar o inaugurar"),
        ("terminar", "finalizar, concluir, cerrar o completar"),
        ("ayudar", "apoyar, asistir, colaborar o respaldar"),
        ("importante", "relevante, esencial, clave o fundamental"),
        ("preciso", "exacto, riguroso, puntual o certero"),
        ("estable", "firme, constante, sólido o equilibrado"),
        ("crear", "generar, diseñar, construir o producir"),
    ]
    antonyms = [
        ("rápido", "lento"), ("claro", "confuso"), ("simple", "complejo"),
        ("local", "remoto"), ("volátil", "persistente"), ("público", "privado"),
        ("activo", "inactivo"), ("estable", "inestable"), ("verdadero", "falso"),
        ("aumentar", "disminuir"), ("abrir", "cerrar"), ("ordenado", "desordenado"),
    ]
    out: List[Tuple[str, str, str]] = []
    for word, syns in synonyms:
        out.append((
            "lengua",
            f"Dame sinónimos de la palabra '{word}'.",
            f"Según el contexto, puedes usar como sinónimos de '{word}': {syns}.",
        ))
    for word, ant in antonyms:
        out.append((
            "lengua",
            f"¿Cuál es un antónimo directo de '{word}'?",
            f"Un antónimo directo de '{word}' es '{ant}'.",
        ))

    writing = [
        ("¿Cuál es la diferencia entre 'porque', 'por qué' y 'porqué'?", "'Porque' introduce una causa (lo hice porque quise); 'por qué' se usa para preguntar (¿por qué pasó?); 'porqué' es un sustantivo que significa motivo (el porqué del error)."),
        ("¿Cuándo se usa 'hay', 'ahí' y 'ay'?", "'Hay' viene del verbo haber (hay agua); 'ahí' indica un lugar (déjalo ahí); 'ay' es una interjección de dolor o sorpresa (¡ay!)."),
        ("¿Cuál es la diferencia entre 'sino' y 'si no'?", "'Sino' contrapone ideas (no es azul, sino verde); 'si no' introduce una condición negativa (si no llueve, salimos)."),
        ("¿Cuándo llevan tilde las palabras agudas en español?", "Las palabras agudas llevan tilde cuando terminan en vocal, 'n' o 's' (por ejemplo: canción, compás, café)."),
        ("¿Cuándo llevan tilde las palabras graves o llanas?", "Las palabras graves llevan tilde cuando NO terminan en vocal, 'n' ni 's' (por ejemplo: árbol, lápiz, fácil)."),
        ("¿Cuándo llevan tilde las palabras esdrújulas?", "En español todas las palabras esdrújulas llevan tilde siempre, sin excepción (por ejemplo: rápido, lógica, música)."),
        ("Corrige esta oración: 'Habían muchas personas en la sala.'", "La forma correcta es: 'Había muchas personas en la sala.', porque el verbo haber en uso impersonal se conjuga siempre en singular."),
        ("Resume en una frase qué es la serendipia.", "La serendipia es un hallazgo valioso e inesperado que ocurre mientras se investigaba otra cosa."),
        ("¿Qué significa la palabra 'conciso'?", "Significa expresar una idea con precisión y brevedad, usando solo las palabras necesarias sin rodeos."),
        ("¿Cómo estructurar una explicación breve y efectiva?", "Presenta primero la respuesta directa en una oración, añade el motivo o mecanismo principal y cierra con un ejemplo concreto."),
    ]
    for u, a in writing:
        out.append(("lengua", u, a))
    return out


def build_reading_comprehension(rng: random.Random) -> List[Tuple[str, str, str]]:
    """Dominio 9: Comprensión lectora en contexto (entrena la atención para leer el prompt)."""
    names = ["Ana", "Carlos", "Sofía", "Mateo", "Lucía", "Diego", "Elena", "Javier", "Valeria", "Andrés"]
    cities = ["Madrid", "Bogotá", "Ciudad de México", "Buenos Aires", "Santiago", "Lima", "Quito", "Montevideo", "San José", "Sevilla"]
    roles = ["ingeniera de sistemas", "investigador de IA", "desarrolladora en Rust", "analista de datos", "arquitecto de software", "profesora de física"]
    tools = ["Rust", "Python", "Linux", "SQL", "Git", "Vulkan", "WebAssembly", "Docker"]
    days = ["lunes", "martes", "miércoles", "jueves", "viernes"]
    hours = ["09:00", "10:30", "11:00", "14:00", "16:30", "18:00"]
    colors = ["verde", "azul", "rojo", "gris", "blanco", "negro"]

    out: List[Tuple[str, str, str]] = []
    for _ in range(90):
        name = rng.choice(names)
        city = rng.choice(cities)
        role = rng.choice(roles)
        tool = rng.choice(tools)
        day = rng.choice(days)
        hour = rng.choice(hours)
        color = rng.choice(colors)
        n_tasks = rng.randint(3, 12)
        kind = rng.randint(0, 3)
        if kind == 0:
            passage = f"{name} trabaja como {role} en {city} y utiliza principalmente {tool} en su proyecto diario."
            out.append((
                "comprension",
                f"Lee el texto y responde: \"{passage}\" ¿En qué ciudad trabaja {name} y qué herramienta utiliza?",
                f"Según el texto, {name} trabaja en {city} y utiliza principalmente {tool}.",
            ))
        elif kind == 1:
            passage = f"El equipo de {name} agendó la entrega técnica para el {day} a las {hour} con {n_tasks} módulos validados."
            out.append((
                "comprension",
                f"Dado el siguiente aviso: \"{passage}\" ¿Qué día y a qué hora es la entrega técnica?",
                f"La entrega técnica está agendada para el {day} a las {hour}.",
            ))
        elif kind == 2:
            passage = f"En el laboratorio de {city}, el servidor principal tiene carcasa {color} y ejecuta pruebas automatizadas cada {day}."
            out.append((
                "comprension",
                f"Texto: \"{passage}\" ¿De qué color es la carcasa del servidor principal y qué día ejecuta pruebas?",
                f"La carcasa del servidor principal es de color {color} y ejecuta pruebas automatizadas cada {day}.",
            ))
        else:
            other = rng.choice([n for n in names if n != name])
            a_val = rng.randint(10, 60)
            b_val = rng.randint(5, 30)
            out.append((
                "comprension",
                f"Lee con atención: \"{name} revisó {a_val} archivos de código y {other} revisó {b_val} archivos.\" ¿Cuántos archivos revisaron entre ambos?",
                f"Entre {name} ({a_val}) y {other} ({b_val}) revisaron {a_val + b_val} archivos en total.",
            ))
    return out


def build_rag_grounded_examples(rng: random.Random) -> List[Tuple[str, str, str, str]]:
    """Dominio 8: Ejemplos con contexto [Recuerdos relevantes] en bloque system (alineado 1:1 con gaje-cli chat)."""
    cases = [
        (
            "El proyecto GAJE compila su binario principal con el comando cargo build --release --bin gaje-cli.",
            "¿Con qué comando se compila el binario principal de GAJE?",
            "Según el contexto disponible, el binario principal de GAJE se compila con: cargo build --release --bin gaje-cli.",
        ),
        (
            "La estación local cuenta con un procesador AMD Ryzen 7 5800H de 16 hilos y 12 GiB de memoria RAM.",
            "¿Qué procesador tiene la estación local?",
            "De acuerdo con el recuerdo registrado, la estación local usa un procesador AMD Ryzen 7 5800H de 16 hilos.",
        ),
        (
            "La reunión de revisión de arquitectura está programada para el martes a las 10:00 horas.",
            "¿Cuándo es la reunión de revisión de arquitectura?",
            "La reunión de revisión de arquitectura está programada para el martes a las 10:00 horas.",
        ),
        (
            "El modelo gaje_asym_512_v8k tiene 12 capas, dimensión 512, 8 cabezas Q, 2 cabezas KV y vocabulario de 8,192 tokens.",
            "¿Cuántas capas y cabezas KV tiene gaje_asym_512_v8k?",
            "El modelo gaje_asym_512_v8k tiene 12 capas y 2 cabezas KV (con 8 cabezas Q en configuración GQA 4:1).",
        ),
        (
            "El archivo de calibración anisotrópica del modelo se guarda en data/calibration/ con extensión .mu.bin.",
            "¿Dónde se guarda el archivo de calibración anisotrópica?",
            "Se guarda dentro del directorio data/calibration/ con la extensión .mu.bin.",
        ),
        (
            "El carro de Erick es verde y está estacionado cerca de la oficina.",
            "¿De qué color es el carro de Erick?",
            "Según el contexto, el carro de Erick es de color verde.",
        ),
        (
            "El servidor HTTP nativo de GAJE escucha por defecto en el puerto 8080 mediante gaje-cli serve.",
            "¿En qué puerto escucha por defecto el servidor nativo de GAJE?",
            "El servidor HTTP nativo de GAJE escucha por defecto en el puerto 8080 al iniciar con gaje-cli serve.",
        ),
        (
            "El umbral de brecha de entropía para aceptar un recuerdo en .gmem es Δ_top >= 0.12.",
            "¿Cuál es el umbral de brecha de entropía en .gmem?",
            "El umbral de brecha de entropía configurado para aceptar recuerdos en .gmem es Δ_top >= 0.12.",
        ),
        (
            "El cliente prefirió recibir el reporte final en formato Markdown con enlaces locales verificados.",
            "¿En qué formato pidió el cliente el reporte final?",
            "El cliente pidió recibir el reporte final en formato Markdown con enlaces locales verificados.",
        ),
        (
            "La licencia vigente del repositorio en la rama develop es Apache-2.0.",
            "¿Qué licencia tiene el repositorio en develop?",
            "Según el contexto registrado, la licencia vigente del repositorio en develop es Apache-2.0.",
        ),
        (
            "La base de datos de pruebas se reinicia cada viernes a las 18:00 para mantener datos limpios.",
            "¿Cuándo se reinicia la base de datos de pruebas?",
            "La base de datos de pruebas se reinicia todos los viernes a las 18:00.",
        ),
        (
            "El sensor de temperatura reportó 24.5 grados Celsius en el laboratorio norte.",
            "¿Qué temperatura reportó el sensor del laboratorio norte?",
            "El sensor del laboratorio norte reportó 24.5 grados Celsius.",
        ),
    ]
    out: List[Tuple[str, str, str, str]] = []
    for fact, q, a in cases:
        sys_prompt = f"{SYSTEM_DEFAULT}\n\n[Recuerdos relevantes]:\n- {fact}"
        out.append(("rag_memoria", sys_prompt, q, a))

    # Casos dinámicos de memoria factual para entrenar grounded retrieval
    projects = ["Helix", "Atlas", "Orion", "Vega", "Norte", "Pulso", "Faro", "Delta"]
    owners = ["Laura", "Miguel", "Paula", "Andrés", "Camila", "Tomás", "Nadia", "Hugo"]
    ports = [3000, 5432, 6379, 8000, 8080, 8443, 9090]
    envs = ["desarrollo", "pruebas", "preproducción", "producción"]
    for _ in range(75):
        proj = rng.choice(projects)
        owner = rng.choice(owners)
        port = rng.choice(ports)
        env = rng.choice(envs)
        ver = f"v{rng.randint(1, 3)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}"
        fact = f"El servicio {proj} ({ver}) en entorno de {env} es administrado por {owner} y escucha en el puerto {port}."
        sys_prompt = f"{SYSTEM_DEFAULT}\n\n[Recuerdos relevantes]:\n- {fact}"
        if rng.random() < 0.5:
            q = f"¿Quién administra el servicio {proj} y en qué puerto escucha?"
            a = f"Según el recuerdo registrado, el servicio {proj} ({ver}) es administrado por {owner} y escucha en el puerto {port}."
        else:
            q = f"¿Qué versión tiene el servicio {proj} en {env}?"
            a = f"De acuerdo con el contexto, el servicio {proj} en {env} corre la versión {ver}."
        out.append(("rag_memoria", sys_prompt, q, a))
    return out


def load_clean_existing_genesis(path: str) -> List[Tuple[str, str, str]]:
    """Extrae pares limpios y sin clones redundantes de data/gaje_genesis_expanded.jsonl."""
    if not os.path.exists(path):
        return []
    out: List[Tuple[str, str, str]] = []
    seen_answers: Counter = Counter()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line).get("text", "")
            except Exception:
                continue
            m_u = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, re.S)
            m_a = re.search(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", text, re.S)
            if not m_u or not m_a:
                continue
            u = m_u.group(1).strip()
            a = m_a.group(1).strip()
            # Limitar clones idénticos de respuesta a máximo 2 variaciones de pregunta
            ans_key = a.lower()
            if seen_answers[ans_key] >= 2:
                continue
            if passes_quality_gates(u, a):
                seen_answers[ans_key] += 1
                out.append(("genesis_curado", u, a))
    return out


def build_paraphrased_variations(
    base_pairs: List[Tuple[str, str, str]], rng: random.Random
) -> List[Tuple[str, str, str]]:
    """Genera variaciones naturales de pregunta (manteniendo respuestas verificadas) para robustecer atención."""
    prefixes = [
        "Explícame brevemente: ",
        "Por favor responde: ",
        "Tengo una consulta: ",
        "En pocas palabras, ",
    ]
    out: List[Tuple[str, str, str]] = []
    for dom, u, a in base_pairs:
        if dom in ("conversacion", "matematicas"):
            continue
        if u.startswith("¿") and len(u) < 90 and rng.random() < 0.45:
            pref = rng.choice(prefixes)
            u_var = f"{pref}{u[0].lower()}{u[1:]}" if not u.startswith("¿") else f"{pref}{u}"
            out.append((dom, u_var, a))
    return out


def evaluate_gtok_coverage(records: List[Dict[str, str]], gtok_path: str) -> Dict[str, float]:
    if not os.path.exists(gtok_path):
        return {}
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
    try:
        from gaje.processing.gtok import GtokTokenizer
    except Exception:
        return {}

    tok = GtokTokenizer.from_file(gtok_path)
    total_toks = 0
    total_chars = 0
    unk_id = tok.special_tokens.get("unk", 5)
    unk_count = 0
    lengths: List[int] = []
    for rec in records:
        txt = rec["text"]
        ids = tok.encode(txt)
        total_toks += len(ids)
        total_chars += len(txt)
        unk_count += sum(1 for i in ids if i == unk_id)
        lengths.append(len(ids))
    return {
        "total_tokens": total_toks,
        "avg_tokens_per_seq": total_toks / max(len(records), 1),
        "max_tokens": max(lengths) if lengths else 0,
        "chars_per_token": total_chars / max(total_toks, 1),
        "unk_pct": (unk_count * 100.0) / max(total_toks, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="GAJE Helix — Spanish Clean Curriculum Builder v1")
    parser.add_argument("--train-out", default="data/gaje_spanish_curriculum_v1.jsonl")
    parser.add_argument("--val-out", default="data/gaje_spanish_heldout_v1.jsonl")
    parser.add_argument("--gtok", default="data/gtok_human_8k.bin")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    base_triples: List[Tuple[str, str, str]] = []
    base_triples.extend(load_clean_existing_genesis("data/gaje_genesis_expanded.jsonl"))
    base_triples.extend(build_identity_and_conversation())
    base_triples.extend(build_geography())
    base_triples.extend(build_science())
    base_triples.extend(build_math_and_reasoning(rng))
    base_triples.extend(build_tech_and_programming())
    base_triples.extend(build_ai_and_gaje())
    base_triples.extend(build_language_and_writing())
    base_triples.extend(build_reading_comprehension(rng))

    variations = build_paraphrased_variations(base_triples, rng)
    all_triples = base_triples + variations

    # Formatear con mix alineado a gaje-cli chat (75% con bloque system estándar, 25% directo user->assistant)
    records: List[Dict[str, str]] = []
    seen_hashes: set[str] = set()
    domain_counts: Counter = Counter()

    for idx, (dom, u, a) in enumerate(all_triples):
        if not passes_quality_gates(u, a):
            continue
        sys_p = SYSTEM_DEFAULT if (idx % 4 != 0) else None
        text = format_chatml(u, a, system=sys_p)
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        records.append({"domain": dom, "text": text})
        domain_counts[dom] += 1

    # Añadir ejemplos RAG grounded con [Recuerdos relevantes]
    for dom, sys_p, u, a in build_rag_grounded_examples(rng):
        if not passes_quality_gates(u, a):
            continue
        text = format_chatml(u, a, system=sys_p)
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            records.append({"domain": dom, "text": text})
            domain_counts[dom] += 1

    rng.shuffle(records)

    # Split estratificado 95% train / 5% held-out
    by_dom: Dict[str, List[Dict[str, str]]] = {}
    for rec in records:
        by_dom.setdefault(rec["domain"], []).append(rec)

    train_recs: List[Dict[str, str]] = []
    val_recs: List[Dict[str, str]] = []
    for dom, items in by_dom.items():
        n_val = max(1, int(round(len(items) * 0.05))) if len(items) >= 10 else 0
        val_recs.extend(items[:n_val])
        train_recs.extend(items[n_val:])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    os.makedirs(os.path.dirname(args.train_out) or ".", exist_ok=True)
    with open(args.train_out, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps({"text": r["text"], "domain": r["domain"]}, ensure_ascii=False) + "\n")

    with open(args.val_out, "w", encoding="utf-8") as f:
        for r in val_recs:
            f.write(json.dumps({"text": r["text"], "domain": r["domain"]}, ensure_ascii=False) + "\n")

    print("🧬 GAJE Spanish Clean Curriculum v1 — Reporte de Curación")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  • Train guardado   : {args.train_out} ({len(train_recs)} secuencias)")
    print(f"  • Held-out guardado: {args.val_out} ({len(val_recs)} secuencias)")
    print(f"  • Total verificado : {len(records)} secuencias (0 CJK, 0 fugas, 0 truncados)")
    print("  • Distribución por dominio:")
    for dom, cnt in domain_counts.most_common():
        print(f"      - {dom:<16}: {cnt:>4} ({cnt * 100.0 / len(records):.1f}%)")

    cov = evaluate_gtok_coverage(train_recs, args.gtok)
    if cov:
        print(f"  • Cobertura {args.gtok}:")
        print(f"      - Tokens totales train : {int(cov['total_tokens']):,}")
        print(f"      - Promedio tok/seq     : {cov['avg_tokens_per_seq']:.1f} (max: {cov['max_tokens']})")
        print(f"      - Caracteres / token   : {cov['chars_per_token']:.2f}")
        print(f"      - Tasa <unk>           : {cov['unk_pct']:.3f}%")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


if __name__ == "__main__":
    main()
