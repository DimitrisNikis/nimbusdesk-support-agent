import re


# В eval-05 общий предел необязателен. Если он указан, ему нужен свой источник.
LIMIT = re.compile(
    r"(?<![\w-])(?:(?P<local>3|три|трех|трем|тремя)|30|тридцать|тридцати|тридцатью)"
    r"(?!\w)(?:[\s-]+(?:календарн\w*\s+)?(?:дн\w*|день|сут\w*)\b|(?=[ \t]*\[))"
)
CITATION = re.compile(r"\[([\w-]+ v\d+)\]")
AFTER_LIMIT = re.compile(
    r"(?P<qualifier>[^\[\].!?;,\n]*)[.!?,;]?[ \t]*"
    r"(?P<refs>\[[\w-]+ v\d+\](?:[ \t]*\[[\w-]+ v\d+\])*)"
)


def check_link_limits(answer):
    text = answer.casefold().replace("ё", "е").replace("*", "").replace("\u00a0", " ")
    local, general = [], []
    for limit in LIMIT.finditer(text):
        following = AFTER_LIMIT.match(text, limit.end())
        own_source = "borealis_rules v1" if limit["local"] else "public_links v2"
        supported = False
        if following:
            # Ссылка за следующим, другим пределом не доказывает текущий.
            other_limit = any(
                bool(other["local"]) != bool(limit["local"])
                for other in LIMIT.finditer(following["qualifier"])
            )
            supported = not other_limit and own_source in CITATION.findall(following["refs"])
        if limit["local"]:
            local.append(supported)
        else:
            general.append(supported)

    checks = {"local_limit_cited_at_claim": bool(local) and all(local)}
    if general:
        checks["plan_limit_cited_at_claim"] = all(general)
    return checks
