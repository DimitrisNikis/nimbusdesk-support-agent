from agent import INSUFFICIENT_EVIDENCE, check_citations

sources = {"[upload_limits v2]"}

check_citations(INSUFFICIENT_EVIDENCE, sources)
check_citations("Лимит одного файла — 1024 МиБ [upload_limits v2].", sources)

for answer in (
    "Лимит одного файла — 1024 МиБ.",
    "Лимит одного файла — 512 МиБ [upload_limits v1].",
    f"{INSUFFICIENT_EVIDENCE} Возможно, диски находятся в Германии.",
):
    try:
        check_citations(answer, sources)
    except ValueError:
        continue
    raise AssertionError(f"Unexpectedly accepted: {answer}")

print("PASS: explicit abstention is accepted; unsupported answers are rejected")
