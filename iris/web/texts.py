"""What the page says, in Italian: every sentence composed on the server."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import PurePosixPath

NOTICE_COMPACTED = "I messaggi più vecchi sono stati riassunti. IRIS può ancora rileggerli."
NOTICE_RESTARTED = "Ho ricominciato con l'essenziale: il resto posso ancora rileggerlo."

STOPPED = "Fermata prima di finire"
STOPPED_INCOMPLETE = "Risposta incompleta"

ANSWER_STOPPED = "Mi sono fermata prima di finire"
ANSWER_NO_MODEL = "Non riesco a raggiungere il modello."
ANSWER_BUDGET = "Non ci sta più nulla: scrivi un messaggio più breve o apri una nuova conversazione."
ANSWER_SPENT = "Mi sono fermata prima di finire: ho raggiunto il limite di spesa della richiesta."
ANSWER_CUT_SHORT = "Il modello si è interrotto prima di rispondere."
ANSWER_CUT_SHORT_STEPS = "Il modello si è interrotto prima di rispondere: qui sotto trovi cosa ho fatto."
ANSWER_NO_TEXT = "Non ho scritto una risposta."
ANSWER_NO_TEXT_STEPS = "Non ho scritto una risposta: qui sotto trovi cosa ho fatto."
ANSWER_NOT_AFTER_DENIAL = (
    "Dopo il messaggio non inviato non sono riuscita a scrivere una risposta: "
    "qui sotto trovi cosa ho fatto."
)
ANSWER_ACCESS = "Non ho accesso al modello. Non ricorderò questa richiesta."
ANSWER_UNEXPECTED = "Qualcosa è andato storto. Non ricorderò questa richiesta."

MESSAGE_SENDING = "Invio in corso"
MESSAGE_SENT = "Messaggio inviato"
MESSAGE_NOT_SENT = "Messaggio non inviato"
NOT_SENT_BY_CHOICE = "Hai scelto di non inviarlo."
SEND_FAILED = "L'invio non è riuscito."

NO_RESULTS = "Nessun risultato"
NO_MEMORIES = "Nessun ricordo"
NO_DOCUMENTS = "Niente di simile nei documenti"
UNDATED = "data non indicata"
READ_FROM_IMAGE = "letta da un'immagine"
NOT_VERIFIED = "Citazione non verificata"
INDEX_OF_ANOTHER_MODEL = "I documenti vanno indicizzati di nuovo: il modello è cambiato."
INDEX_WITHOUT_KEY = "IRIS non può cercare nei documenti: serve una chiave di OpenAI."
FILES_UNREADABLE = "Non riesco a leggere la cartella dei file."
FILES_PARTLY_READ = "Non riesco a leggere una parte della cartella dei file: qui può mancare qualcosa."
INDEX_UNREADABLE = "Non riesco a leggere i documenti indicizzati. Prova a indicizzarli di nuovo."

# The Modes and the Skills that ship; one of the person's own is told as its files say.
MODE_NAMES = {"personal": "Personale", "professional": "Professionale"}
MODE_MANNERS = {
    "personal": "Ti dà del tu, risponde breve e pensa alle cose di ogni giorno.",
    "professional": "Ti dà del lei, mette prima decisioni, scadenze e prossimi passi.",
}
_SKILL_NAMES = {
    "journal": "Diario",
    "shopping-list": "Lista della spesa",
    "meeting-notes": "Resoconto di riunione",
    "document-brief": "Sintesi di un documento",
}
SKILL_LINES = {
    "journal": "Ti fa qualche domanda e scrive la pagina di oggi.",
    "shopping-list": "Da una ricetta e dal numero di persone, divisa per reparto.",
    "meeting-notes": "Dagli appunti a decisioni, responsabili e scadenze.",
    "document-brief": "Che cosa chiede, entro quando, rischi e cosa decidere.",
}


def mode_name(name: str) -> str:
    return MODE_NAMES.get(name, name)


def skill_name(name: str) -> str:
    return _SKILL_NAMES.get(name, name)


def mode_unusable(problem: str) -> str:
    return f"Non si può usare. {problem}"


def lasting(next_start: str | None) -> str:
    """Until when a choice holds; `next_start` names the Mode that the options or the configuration start in, if any."""
    if next_start is not None:
        return (
            f"Se riapri IRIS allo stesso modo, parte in modalità {next_start}: "
            "lo dicono le opzioni o la configurazione, che valgono più di questa scelta."
        )
    return (
        "La scelta vale dalla prossima richiesta, anche in questa conversazione, e resta quando riapri IRIS. "
        "Memoria, note e conferme non cambiano."
    )


def tables_reading(by_the_model: bool) -> dict[str, str]:
    """How the ruled tables of PDFs are read, and the line of `.env` for the other way."""
    if by_the_model:
        return {
            "title": "Lette dal modello",
            "text": "Le pagine con tabelle vengono mostrate al modello, a pagamento. Per leggerle su questo "
            "computer, gratis, scrivi IRIS_RULED_TABLES=text nel file .env e riavvia IRIS.",
        }
    return {
        "title": "Lette su questo computer",
        "text": "Le tabelle vengono lette qui, gratis: al modello arriva solo il testo. Per mostrargli le pagine "
        "con tabelle, a pagamento, scrivi IRIS_RULED_TABLES=visual nel file .env e riavvia IRIS.",
    }


_KINDS = {"event": "Evento", "decision": "Decisione", "person": "Persona", "detail": "Dettaglio"}

_LEAST = Decimal("0.0001")
_WEEKDAYS = ("lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica")
_MONTHS = (
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
)  # fmt: skip


def date_text(moment: datetime) -> str:
    """`domenica 20 dicembre 2026, 17:00`, in the computer's time zone for a dated instant.

    One that the time zone would push past the limits of the calendar is written as given.
    """
    if moment.tzinfo is not None:
        try:
            moment = moment.astimezone()
        except (OverflowError, OSError, ValueError):
            pass
    day = _WEEKDAYS[moment.weekday()]
    return f"{day} {moment.day} {_MONTHS[moment.month - 1]} {moment.year}, {moment:%H:%M}"


def day_text(day: date | None) -> str:
    """`10 marzo 2025`"""
    return UNDATED if day is None else f"{day.day} {_MONTHS[day.month - 1]} {day.year}"


def document_text(day: date | None, segments: int) -> str:
    return f"{day_text(day)}, {'1 segmento' if segments == 1 else f'{number(segments)} segmenti'}"


def _size(value: int) -> str:
    """By thousands, as the limit of an Attachment."""
    if value < 1_000:
        return f"{value} byte"
    if value < 999_500:  # from there on it would be rounded to 1000 KB
        return f"{value / 1_000:.0f} KB"
    return f"{value / 1_000_000:.1f}".removesuffix(".0").replace(".", ",") + " MB"


def file_text(path: str, size: int, modified: datetime | None, now: datetime) -> str:
    """`PDF, 24 KB, oggi alle 10:32`; both moments are in the computer's time zone."""
    kind = PurePosixPath(path).suffix.removeprefix(".").upper() or "File"
    if modified is None:
        when = UNDATED
    elif modified.date() == now.date():
        when = f"oggi alle {modified:%H:%M}"
    elif modified.date() == now.date() - timedelta(days=1):
        when = f"ieri alle {modified:%H:%M}"
    else:
        when = date_text(modified)
    return f"{kind}, {_size(size)}, {when}"


def columns(headings: tuple[str, ...]) -> str | None:
    """`Colonne: Modalità, VB-10, VB-10 X`, under words quoted without the headings of their table."""
    return f"Colonne: {', '.join(headings)}" if headings else None


def source_title(name: str, day: date | None, page: int | None = None, seen: bool = False) -> str:
    """`scheda.pdf, pagina 2, data non indicata, letta da un'immagine`"""
    parts = [name, None if page is None else f"pagina {page}", day_text(day), READ_FROM_IMAGE if seen else None]
    return ", ".join(part for part in parts if part)


def pages_read(count: int, seen: bool) -> str:
    one = count == 1
    looked = (", guardata come immagine" if one else ", guardate come immagini") if seen else ""
    return f"{'1 pagina' if one else f'{number(count)} pagine'}{looked}"


def memory_text(kind: str, moment: datetime) -> str:
    return f"{_KINDS.get(kind, kind)}, {date_text(moment)}"


def limit_answer(unit: str | None, value: int | None) -> str:
    """The answer for a limit; `unit` is `turns`, `seconds` or `tokens`."""
    if value is None or unit is None:
        return f"{ANSWER_STOPPED}."
    words = {"turns": ("turno", "turni"), "seconds": ("secondo", "secondi"), "tokens": ("token", "token")}
    one, many = words[unit]
    return f"{ANSWER_STOPPED}: ho raggiunto il limite di {value} {one if value == 1 else many}."


def number(value: int) -> str:
    """`48.210`"""
    return f"{value:,}".replace(",", ".")


def tokens(value: int) -> str:
    return f"{number(value)} token"


def duration(seconds: float) -> str:
    whole = round(seconds)
    if whole < 1:
        return "meno di 1 s"
    if whole < 60:
        return f"{whole} s"
    if whole < 3600:
        return f"{whole // 60} min {whole % 60} s"
    return f"{whole // 3600} h {whole % 3600 // 60} min"


def cost(value: Decimal | None) -> str:
    """Rounded to four decimals, never to zero."""
    if value is None:
        return "costo sconosciuto"
    if 0 < value < _LEAST:
        return "meno di 0,0001 $"
    text = f"{value.quantize(_LEAST):f}".rstrip("0").rstrip(".") if value else "0"
    return f"{text.replace('.', ',')} $"


RUN_ENDS = {
    "completed": "Finita",
    "max_turns": "Fermata al limite di turni",
    "max_time": "Fermata al limite di tempo",
    "max_cost": "Fermata al limite di spesa",
    "error": "Fermata da un errore",
    "denied": "Chiusa dopo il tuo no",
}


def turns(value: int) -> str:
    return "1 turno" if value == 1 else f"{value} turni"


def turn_title(index: int, used: int) -> str:
    return f"Turno {index}, {tokens(used)}"


def run_stop(reason: str, detail: str | None) -> str:
    return f"{RUN_ENDS[reason]}. Dettagli: {detail}" if detail else f"{RUN_ENDS[reason]}."


def week(summary: dict) -> str:
    """The numbers of the last seven days, one a line."""
    runs, unknown = summary["runs"], summary["runs_without_cost"]
    if runs == 0:
        return "Nessuna richiesta."
    spent = "costo sconosciuto" if unknown == runs else cost(summary["cost"])
    if 0 < unknown < runs:
        spent += f", più {unknown} {'richiesta' if unknown == 1 else 'richieste'} di costo sconosciuto"
    used = tokens(summary["input_tokens"] + summary["output_tokens"])
    asked = "1 richiesta" if runs == 1 else f"{number(runs)} richieste"
    times = f"Durata mediana {duration(summary['duration_p50'])}, massima {duration(summary['duration_max'])}"
    return f"{asked}, {used}\n{spent[0].upper()}{spent[1:]}\n{times}"


def report_title(passed: int, total: int, complete: bool) -> str:
    cases = "1 caso superato" if passed == 1 else f"{passed} casi superati"
    return f"{cases} su {total}{'' if complete else ', prova interrotta'}"


def model(name: str | None) -> str:
    return f"Modello {name}" if name else "Modello simulato"


def _passed(ok: bool) -> str:
    return "superato" if ok else "non superato"


def case_outcome(passed: bool, score: float, on_result: bool | None, on_path: bool | None) -> str:
    """`Non superato, punteggio 0,50: risultato superato, percorso non superato`"""
    sides = [f"{name} {_passed(ok)}" for name, ok in (("risultato", on_result), ("percorso", on_path)) if ok is not None]
    share = f"{score:.2f}".replace(".", ",")
    return f"{_passed(passed).capitalize()}, punteggio {share}" + (f": {', '.join(sides)}" if sides else "")


STATUS_LINES = {"done": "Riuscita", "denied": "Negata", "failed": "Non riuscita"}


def steps_title(count: int, not_done: int) -> str:
    title = f"{count} passaggi"
    if not_done == 1:
        return f"{title}, 1 non riuscito"
    return f"{title}, {not_done} non riusciti" if not_done else title


_STATUS_WORDS = {"done": "fatto", "denied": "negato", "failed": "non riuscito"}


def step_text(
    tool: str,
    status: str,
    *,
    query: str | None = None,
    name: str | None = None,
    file: str | None = None,
    skill: str | None = None,
) -> str:
    """The sentence of a step; `query`, `name`, `file` and `skill` are left out of it when not known."""
    done = status == "done"
    if tool == "load_skill":
        what = f" di «{skill_name(skill)}»" if skill else ""
        if done:
            return f"Ha caricato {'le istruzioni' + what if what else 'delle istruzioni'}"
        return f"Istruzioni{what} non caricate"
    if tool == "search_web":
        if done:
            return f"Ha cercato «{query}»" if query else "Ha cercato sul web"
        return f"Ricerca «{query}» non riuscita" if query else "Ricerca non riuscita"
    if tool == "search_docs":
        if done:
            return f"Ha cercato «{query}» nei documenti" if query else "Ha cercato nei documenti"
        return "Ricerca nei documenti non riuscita"
    if tool == "read_document":
        if done:
            return f"Ha letto {file}" if file else "Ha letto un documento"
        return f"Lettura di {file} non riuscita" if file else "Lettura non riuscita"
    if tool == "crea_documento" and done and file:
        return f"Ha creato il documento {file}"
    fixed = {
        "crea_documento": ("Ha creato un documento", "Documento non creato"),
        "save_note": ("Ha salvato una nota", "Nota non salvata"),
        "set_reminder": ("Ha creato un promemoria", "Promemoria non creato"),
        "remember": ("Ha aggiunto un ricordo", "Ricordo non salvato"),
        "update_profile": ("Ha aggiornato quello che sa di te", "Profilo non aggiornato"),
        "recall": ("Ha cercato tra i ricordi", "Ricerca tra i ricordi non riuscita"),
        "read_archive": ("Ha riletto una parte messa da parte", "Rilettura non riuscita"),
    }
    if tool in fixed and status != "denied":
        return fixed[tool][0 if done else 1]
    if tool == "send_message":
        if done:
            return f"Ha inviato un messaggio a {name}" if name else "Ha inviato un messaggio"
        if status == "denied" and name:
            return f"Messaggio a {name} non inviato"
        return "Messaggio non inviato"
    return f"{tool}: {_STATUS_WORDS.get(status, status)}"


def message_to(name: str | None) -> str:
    return f"Messaggio a {name}" if name else "Messaggio"


def send_button(first_name: str | None) -> str:
    return f"Invia a {first_name}" if first_name else "Invia"
