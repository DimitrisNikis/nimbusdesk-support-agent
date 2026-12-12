"""Compare a single file with a documented cap and explicitly supplied free space."""

import re
from dataclasses import dataclass
from decimal import Decimal

_UNITS = {}
for power, (iec, si) in enumerate(
    zip(("КиБ", "МиБ", "ГиБ", "ТиБ"), ("КБ", "МБ", "ГБ", "ТБ")), 1
):
    for spelling in (iec, "KMGT"[power - 1] + "iB"):
        _UNITS[spelling.casefold()] = (1024**power, iec)
    for spelling in (si, "KMGT"[power - 1] + "B"):
        _UNITS[spelling.casefold()] = (1000**power, si)
_UNITS.update({"б": (1, "Б"), "b": (1, "Б")})
_SIZE = re.compile(
    r"(?<![\w.,+–—-])(\d{1,15}(?:[.,]\d{1,9})?)\s*(" + "|".join(_UNITS) + r")(?!\w)",
    re.I,
)


@dataclass(frozen=True)
class Size:
    bytes: Decimal
    label: str

    @classmethod
    def from_match(cls, match):
        number, unit = match.groups()
        factor, label = _UNITS[unit.casefold()]
        return cls(Decimal(number.replace(",", ".")) * factor, f"{number} {label}")


def hypothetical_upload(question):
    if not re.search(r"\b(?:допустим|предположим|если|пусть)\b", question, re.I):
        return None
    if re.search(
        r"\b(?:проверь|покажи)\s+(?:наш\w*\s+|мой\s+)?(?:реальн|фактическ|текущ)\w*"
        r"|\b(?:создай|подготовь|измени|запомни|забудь)\b",
        question,
        re.I,
    ):
        return None
    amounts = list(_SIZE.finditer(question))
    if len(amounts) != 2:
        return None
    sizes = {}
    for m in amounts:
        before, after = question[: m.start()], question[m.end() :]
        file_size = re.search(
            r"\bфайл(?:а)?(?:\s+(?:размером|весом|весит|на))?\s*$", before, re.I
        )
        free = re.search(
            r"\b(?:свободно|свободного места|осталось)(?:\s+места)?\s*$", before, re.I
        )
        if not free and not file_size:
            free = re.match(r"\s+(?:свободно|свободного места)\b", after, re.I)
        if file_size:
            sizes["file"] = Size.from_match(m)
        elif free:
            sizes["free"] = Size.from_match(m)
    if len(sizes) == 2:
        return sizes["file"], sizes["free"]
    return None


def storage_sources(plan, chunks):
    rules = {"file_limit": {}, "quota": {}}
    entry = re.compile(
        rf"(?:^|[,;:]|\b(?:на|для)\s+)\s*{re.escape(plan)}\s*[—–:-]\s*", re.I
    )
    for chunk in chunks:
        if chunk.get("scope") != "public" or chunk.get("source_kind") != "manual":
            continue
        source = chunk["source"]
        key = f"{source['document_id']} v{source['version']} #{chunk['chunk_id']}"
        for sentence in re.split(r"(?<=[.!?])\s+|\n", chunk["text"]):
            heading, sep, values = sentence.partition(":")
            if not sep:
                heading, values = chunk["title"], sentence
            file_cap = re.search(r"файл", heading, re.I) and re.search(
                r"размер|лимит|предел", heading, re.I
            )
            quota = re.search(r"квот|[её]мкост", heading, re.I)
            if bool(file_cap) == bool(quota):
                continue
            entries = list(entry.finditer(values))
            if len(entries) != 1:
                continue
            amount = _SIZE.match(values[entries[0].end() :])
            if amount:
                field = "file_limit" if file_cap else "quota"
                rules[field][key] = (
                    Size.from_match(amount),
                    f"[{source['document_id']} v{source['version']}]",
                )
    return rules


def render_upload(selection, rules, sizes, plan, insufficient):
    if any(selection.get(k) not in choices for k, choices in rules.items()):
        return [insufficient]
    file, free = sizes
    cap, cap_ref = rules["file_limit"][selection["file_limit"]]
    quota, quota_ref = rules["quota"][selection["quota"]]
    if free.bytes > quota.bytes:
        return [
            f"По условию свободно {free.label}, что больше суммарной квоты {plan} "
            f"в {quota.label}. Уточните остаток или тариф. {quota_ref}"
        ]

    oversized = file.bytes > cap.bytes
    out_of_space = file.bytes > free.bytes
    size_reason = (
        "Загрузка невозможна из-за размера файла"
        if oversized
        else "Файл укладывается в лимит"
    )
    space_reason = (
        "Загрузка невозможна из-за нехватки места"
        if out_of_space
        else "Свободного места достаточно"
    )
    size_line = f"{size_reason}: размер файла — {file.label}, максимум на {plan} — {cap.label}. {cap_ref}"
    space_line = (
        f"{space_reason}: по условию свободно {free.label}, файл занимает {file.label}, "
        f"суммарная квота {plan} — {quota.label}. {quota_ref}"
    )
    if out_of_space and not oversized:
        return [space_line, size_line]
    if not oversized and not out_of_space:
        size_line = "По этим двум ограничениям загрузка возможна. " + size_line
    return [size_line, space_line]
