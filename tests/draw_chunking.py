"""Draws the documents of `evals/chunking`, with what a visual Reading gives of each page.

    python -m tests.draw_chunking    writes them again

The firm and its data are invented. The questions, `domande.jsonl`, are written by hand.
"""

from __future__ import annotations

import json
import textwrap

from PIL import Image, ImageDraw, ImageFont

from iris.runtime.cases import CASES
from tests.draw_fixtures import HEIGHT, WIDTH, Page, pdf

CORPUS = CASES / "chunking"
LEFT = 45
LEADING = 14

HIRE = ["Attrezzo", "Codice", "Tariffa giornaliera", "Tariffa settimanale", "Cauzione", "Peso"]
HIRE_WIDTHS = [155, 50, 90, 95, 60, 55]
TOOLS = [
    line.split(" | ")
    for line in """\
Aspiratore solidi e liquidi | PU-03 | 12 € | 44 € | 50 € | 11 kg
Avvitatore a impulsi | EL-07 | 10 € | 36 € | 80 € | 1,6 kg
Betoniera 130 litri | ED-01 | 18 € | 65 € | 100 € | 54 kg
Betoniera 190 litri | ED-02 | 24 € | 88 € | 150 € | 72 kg
Canalina per macerie | ED-09 | 9 € | 32 € | 50 € | 8 kg
Carotatrice | EL-21 | 38 € | 140 € | 250 € | 13 kg
Cesoia per lamiera | EL-15 | 14 € | 50 € | 80 € | 2,7 kg
Compattatore a piastra | ED-14 | 35 € | 126 € | 200 € | 83 kg
Compressore 24 litri | AR-01 | 13 € | 47 € | 80 € | 22 kg
Compressore 100 litri | AR-02 | 22 € | 80 € | 150 € | 64 kg
Decespugliatore | GI-04 | 17 € | 62 € | 100 € | 7,5 kg
Deumidificatore | CL-02 | 20 € | 70 € | 120 € | 33 kg
Flessibile 230 mm | EL-11 | 11 € | 40 € | 80 € | 5,4 kg
Fresatrice verticale | LE-06 | 13 € | 47 € | 100 € | 4,2 kg
Generatore 3 kW | EN-01 | 28 € | 100 € | 200 € | 42 kg
Generatore 6 kW | EN-02 | 45 € | 160 € | 300 € | 89 kg
Idropulitrice ad acqua calda | PU-08 | 48 € | 172 € | 300 € | 96 kg
Idropulitrice ad acqua fredda | PU-07 | 21 € | 76 € | 120 € | 28 kg
Levigatrice a nastro | LE-02 | 12 € | 43 € | 80 € | 4,4 kg
Levigatrice da parete | LE-04 | 23 € | 84 € | 150 € | 3,9 kg
Levigatrice per pavimenti | LE-05 | 52 € | 185 € | 300 € | 78 kg
Livella laser | MI-01 | 19 € | 68 € | 200 € | 0,9 kg
Martello demolitore 10 kg | EL-18 | 26 € | 94 € | 150 € | 10,5 kg
Martello demolitore 16 kg | EL-19 | 34 € | 122 € | 200 € | 17 kg
Martello perforatore | EL-16 | 15 € | 54 € | 100 € | 3,4 kg
Miscelatore per malta | ED-05 | 12 € | 43 € | 50 € | 5,8 kg
Motosega 40 cm | GI-07 | 20 € | 72 € | 150 € | 5,1 kg
Motozappa | GI-09 | 32 € | 116 € | 200 € | 58 kg
Paranco elettrico | SO-03 | 25 € | 90 € | 150 € | 17 kg
Pialla elettrica | LE-08 | 10 € | 36 € | 80 € | 3,1 kg
Pistola termica | CL-07 | 6 € | 22 € | 30 € | 0,8 kg
Pompa sommersa | ID-01 | 14 € | 50 € | 80 € | 9,5 kg
Ponteggio su ruote | SO-06 | 27 € | 97 € | 200 € | 110 kg
Rilevatore di cavi e tubi | MI-04 | 8 € | 29 € | 100 € | 0,5 kg
Riscaldatore a gas | CL-05 | 16 € | 58 € | 80 € | 14 kg
Saldatrice a filo | EN-08 | 24 € | 86 € | 200 € | 36 kg
Saldatrice a inverter | EN-07 | 17 € | 61 € | 150 € | 7,2 kg
Scala telescopica | SO-01 | 9 € | 32 € | 80 € | 15 kg
Scanalatrice | EL-23 | 22 € | 79 € | 150 € | 6,3 kg
Scarificatore | GI-12 | 21 € | 75 € | 120 € | 31 kg
Sega circolare | LE-10 | 11 € | 40 € | 80 € | 4,6 kg
Seghetto alternativo | LE-11 | 7 € | 25 € | 50 € | 2,4 kg
Soffiatore per foglie | GI-03 | 13 € | 47 € | 80 € | 4,3 kg
Tagliaerba a scoppio | GI-01 | 19 € | 68 € | 120 € | 29 kg
Tagliapiastrelle ad acqua | ED-11 | 23 € | 83 € | 150 € | 37 kg
Tagliasiepi | GI-06 | 12 € | 43 € | 80 € | 5,9 kg
Tassellatore a batteria | EL-17 | 16 € | 57 € | 150 € | 3,6 kg
Trabattello pieghevole | SO-05 | 18 € | 64 € | 100 € | 46 kg
Transpallet manuale | SO-08 | 14 € | 50 € | 100 € | 68 kg
Trapano a colonna | LE-14 | 20 € | 71 € | 120 € | 51 kg
Troncatrice per legno | LE-12 | 18 € | 64 € | 120 € | 19 kg""".splitlines()
]
HIRE_PAGES = [TOOLS[:15], TOOLS[15:35], TOOLS[35:]]
HIRE_BEFORE = [
    "Noleggi Tornavento S.n.c. affitta attrezzi a privati e imprese dal banco di via dei Mulini 14, a Borgo Selva. "
    "Siamo aperti dal lunedì al sabato, dalle 7:30 alle 18:30.",
    "I prezzi comprendono l'IVA e valgono dal 1° marzo 2026. La settimana conta sette giorni di calendario, "
    "compreso quello in cui l'attrezzo si porta via. Dischi, punte e carburante si pagano a parte.",
]
HIRE_AFTER = [
    "La somma lasciata in garanzia si rende al rientro dell'attrezzo, dopo una prova al banco. "
    "Chi riporta un attrezzo sporco paga 8 € per la pulizia.",
    "Per ogni giorno di ritardo si aggiunge il prezzo di un giorno intero. Chi avvisa per telefono entro le 12 non paga il primo.",
]

CARRYING = [
    "Portiamo a casa o in cantiere gli attrezzi che non entrano in macchina, e torniamo a prenderli alla fine del noleggio.",
    "Il furgone parte alle 8. Chi vuole sapere l'ora di arrivo chiama il banco la mattina stessa, dalle 7:30.",
    "All'arrivo serve una persona che firmi la bolla. Senza nessuno sul posto il furgone riparte e il viaggio si paga lo stesso.",
]
RETURNING = [
    "Per il ritiro l'attrezzo va lasciato al piano terra, asciutto e con il serbatoio vuoto.",
    "Un danno si segnala subito, con una foto. Le parti che si consumano con l'uso non sono un danno.",
    "Le macchine oltre i 100 kg si scaricano con la sponda: davanti all'ingresso servono tre metri liberi e un fondo piano.",
]
ZONES = [
    ["Località", "Giorni di passaggio", "Costo del trasporto", "Preavviso", "Carico massimo"],
    ["Borgo Selva", "da lunedì a venerdì", "15 €", "4 ore", "1.200 kg"],
    ["Riva Bassa", "da lunedì a venerdì", "20 €", "1 giorno", "1.200 kg"],
    ["Pianalto", "lunedì e giovedì", "28 €", "1 giorno", "1.200 kg"],
    ["Castel Dorino", "martedì e venerdì", "28 €", "1 giorno", "800 kg"],
    ["Colle Arso", "mercoledì", "35 €", "2 giorni", "800 kg"],
    ["Valle Scura", "martedì", "42 €", "2 giorni", "600 kg"],
    ["Montefosco", "giovedì", "48 €", "3 giorni", "600 kg"],
    ["Isola dei Salici", "venerdì", "55 €", "3 giorni", "350 kg"],
]

LIFTS = [
    ["Caratteristica", "TN-80", "TN-120"],
    ["Altezza di lavoro", "8 m", "11,8 m"],
    ["Portata della cesta", "230 kg", "320 kg"],
    ["Persone a bordo", "2", "3"],
    ["Larghezza", "0,76 m", "1,17 m"],
    ["Peso", "1.530 kg", "2.780 kg"],
    ["Tempo di salita", "22 s", "38 s"],
    ["Pendenza superabile", "25%", "25%"],
]
LIFT_BEFORE = (
    "Le piattaforme a forbice salgono in verticale e servono per lavorare a lungo in quota: tinteggiature, impianti, insegne. "
    "Le noleggiamo in due misure: la più piccola passa dalle porte, la più grande è per i capannoni."
)
LIFT_AFTER = "Chi le usa mostra al banco l'attestato di formazione. Con vento forte si lavora solo al chiuso."
CAPTION = "Figura 1. Le parti da controllare prima di salire."
FIGURE = "[Disegno di una piattaforma a forbice vista di lato, con tre parti indicate: cesta, forbice, comandi a terra]"


def markdown(rows: list[list[str]]) -> str:
    return "\n".join(f"| {' | '.join(cells)} |" for cells in rows)


def headed(rows: list[list[str]]) -> str:
    headings, *others = rows
    return "\n".join([markdown([headings]), "|" + "---|" * len(headings), markdown(others)])


def footer(page: Page, words: str) -> str:
    page.text(LEFT, HEIGHT - 35, words, 8)
    return words


def paragraphs(page: Page, x: float, y: float, texts: list[str], letters: int) -> float:
    """Each text in lines of at most so many letters; gives where the next thing may go."""
    for text in texts:
        for line in textwrap.wrap(text, letters):
            page.text(x, y, line, 10)
            y += LEADING
        y += 6
    return y


def table(page: Page, top: float, rows: list[list[str]], widths: list[int], height: float, *, ruled: bool) -> float:
    """The rows from `top` down; gives the foot of the last."""
    foot = top + height * len(rows)
    for number, cells in enumerate(rows):
        x = LEFT
        for words, width in zip(cells, widths, strict=True):
            page.text(x + 5, top + height * number + height / 2 + 3, words, 9)
            x += width
    if ruled:
        for number in range(len(rows) + 1):
            page.line(LEFT, top + height * number, LEFT + sum(widths), top + height * number)
        for column in range(len(widths) + 1):
            x = LEFT + sum(widths[:column])
            page.line(x, top, x, foot)
    return foot


def price_list() -> tuple[list[Page], list[str]]:
    """A ruled table over three pages: the second has the headings again, the third has not."""
    one, two, three = HIRE_PAGES
    pages = [Page(), Page(), Page()]
    feet = [footer(page, f"Noleggi Tornavento S.n.c. - Listino 2026 - {n} di 3") for n, page in enumerate(pages, start=1)]
    pages[0].text(LEFT, 70, "Listino noleggio 2026", 18)
    y = paragraphs(pages[0], LEFT, 100, HIRE_BEFORE, 100)
    table(pages[0], y + 10, [HIRE, *one], HIRE_WIDTHS, 32, ruled=True)
    table(pages[1], 60, [HIRE, *two], HIRE_WIDTHS, 32, ruled=True)
    y = table(pages[2], 60, three, HIRE_WIDTHS, 32, ruled=True)
    pages[2].text(LEFT, y + 40, "Rientro e ritardi", 13)
    paragraphs(pages[2], LEFT, y + 62, HIRE_AFTER, 100)
    return pages, [
        "\n\n".join(["# Listino noleggio 2026", *HIRE_BEFORE, headed([HIRE, *one]), feet[0]]),
        "\n\n".join([headed([HIRE, *two]), feet[1]]),
        # Who sees only this page has no headings to write, and must not make them up.
        "\n\n".join([markdown(three), "## Rientro e ritardi", *HIRE_AFTER, feet[2]]),
    ]


def deliveries() -> tuple[list[Page], list[str]]:
    """Two columns of text, then a table without borders."""
    page = Page().text(LEFT, 70, "Consegne e ritiri", 18)
    right = WIDTH / 2 + 15
    page.text(LEFT, 105, "Come arriva l'attrezzo", 13).text(right, 105, "Come si restituisce", 13)
    y = max(paragraphs(page, LEFT, 127, CARRYING, 48), paragraphs(page, right, 127, RETURNING, 48))
    page.text(LEFT, y + 30, "Dove arriviamo", 13)
    table(page, y + 42, ZONES, [110, 120, 110, 75, 90], 24, ruled=False)
    foot = footer(page, "Noleggi Tornavento S.n.c. - Consegne e ritiri")
    text = [
        "# Consegne e ritiri", "## Come arriva l'attrezzo", *CARRYING, "## Come si restituisce", *RETURNING,
        "## Dove arriviamo", headed(ZONES), foot,
    ]  # fmt: skip
    return [page], ["\n\n".join(text)]


def lift() -> Image.Image:
    drawn = Image.new("RGB", (1000, 700), "white")
    pen, font = ImageDraw.Draw(drawn), ImageFont.load_default(34)
    pen.rectangle((180, 520, 620, 590), outline="black", width=5)
    for x in (240, 560):
        pen.ellipse((x - 40, 570, x + 40, 650), outline="black", width=5, fill="white")
    for low in (520, 400, 280):
        pen.line((210, low, 590, low - 120), "black", 8)
        pen.line((590, low, 210, low - 120), "black", 8)
    pen.rectangle((160, 140, 640, 160), fill="black")
    for x in (165, 320, 480, 635):
        pen.line((x, 40, x, 140), "black", 5)
    pen.line((165, 40, 635, 40), "black", 5)
    for y, words in ((90, "cesta"), (340, "forbice"), (555, "comandi a terra")):
        pen.line((650 if y != 340 else 560, y, 710, y), "gray", 3)
        pen.text((725, y - 22), words, "black", font)
    return drawn


def lifts() -> tuple[list[Page], list[str]]:
    """An image with its caption, then a small ruled table."""
    page = Page().text(LEFT, 70, "Piattaforme a forbice", 18)
    y = paragraphs(page, LEFT, 100, [LIFT_BEFORE], 100)
    page.image(lift(), LEFT, y + 5, 400, 280)
    page.text(LEFT, y + 302, CAPTION, 9)
    page.text(LEFT, y + 340, "Dati tecnici", 13)
    y = table(page, y + 352, LIFTS, [160, 100, 100], 24, ruled=True)
    paragraphs(page, LEFT, y + 25, [LIFT_AFTER], 100)
    foot = footer(page, "Noleggi Tornavento S.n.c. - Piattaforme a forbice")
    text = ["# Piattaforme a forbice", LIFT_BEFORE, FIGURE, CAPTION, "## Dati tecnici", headed(LIFTS), LIFT_AFTER, foot]
    return [page], ["\n\n".join(text)]


def all_files() -> dict[str, bytes]:
    """The files of the corpus the script writes, by their path in it."""
    documents = {
        "consegne-e-ritiri.pdf": deliveries(),
        "listino-noleggio.pdf": price_list(),
        "piattaforme-a-forbice.pdf": lifts(),
    }
    read = {
        name: {"testo": "\n\n".join(f"[pagina {n}]\n\n{text}" for n, text in enumerate(texts, start=1))}
        for name, (_, texts) in documents.items()
    }
    files = {f"documenti/{name}": pdf(pages) for name, (pages, _) in documents.items()}
    files["letture.json"] = (json.dumps(read, ensure_ascii=False, indent=1) + "\n").encode()
    return files


def main() -> None:
    (CORPUS / "documenti").mkdir(parents=True, exist_ok=True)
    for name, data in all_files().items():
        (CORPUS / name).write_bytes(data)


if __name__ == "__main__":
    main()
