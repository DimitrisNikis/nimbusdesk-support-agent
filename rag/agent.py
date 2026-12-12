import argparse
import asyncio
import json
import os
import re
from uuid import UUID, uuid4

from encoder import MODEL_ID
from history import connect_history, save_turn, start_turn
from llm_calls import (
    MAX_OUTPUT_PER_CALL,
    MAX_TOOL_CALLS,
    RequestBudget,
    call_model,
    configured_model,
)
from memory import forget, recall_memory, remember
from nimbusdesk_client import nimbusdesk_get, nimbusdesk_request
from openai import AsyncOpenAI
from prompts import (
    CONFIG_NAME,
    INSTRUCTIONS,
    INSUFFICIENT_EVIDENCE,
    ORG_POLICY_ROUTING,
    REFERENCE_ROUTING,
)
from search import search_knowledge
from storage_rules import hypothetical_upload, render_upload, storage_sources
from telemetry import child_span
from tool_errors import InvalidToolCall

SEARCH_TOOL = {
    "type": "function",
    "name": "search_knowledge",
    "description": "Найти действующие правила и документацию NimbusDesk по вопросу.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Поисковый запрос на языке пользователя.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}


ACCOUNT_TOOL = {
    "type": "function",
    "name": "get_account",
    "description": "Получить текущий тариф, регион и квоту организации пользователя.",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "strict": True,
}


SERVICE_IDS = ("upload", "auth", "search")

STATUS_TOOL = {
    "type": "function",
    "name": "get_service_status",
    "description": "Проверить текущее состояние сервиса в регионе организации пользователя.",
    "parameters": {
        "type": "object",
        "properties": {
            "service_id": {
                "type": "string",
                "enum": list(SERVICE_IDS),
                "description": "upload — загрузка файлов, auth — вход, search — поиск.",
            }
        },
        "required": ["service_id"],
        "additionalProperties": False,
    },
    "strict": True,
}


TICKET_TOOL = {
    "type": "function",
    "name": "get_ticket",
    "description": "Получить доступное пользователю обращение NimbusDesk по его номеру.",
    "parameters": {
        "type": "object",
        "properties": {
            "ticket_id": {
                "type": "string",
                "description": "Номер обращения из запроса пользователя.",
            }
        },
        "required": ["ticket_id"],
        "additionalProperties": False,
    },
    "strict": True,
}


DRAFT_FIELDS = {
    "service_id": {
        "type": "string",
        "enum": list(SERVICE_IDS),
        "description": "Сервис, к которому относится обращение.",
    },
    "subject": {
        "type": "string",
        "description": "Краткая тема обращения.",
    },
    "description": {
        "type": "string",
        "description": "Описание проблемы со слов пользователя и её известных обстоятельств.",
    },
    "priority": {
        "type": "string",
        "enum": ["P1", "P2", "P3"],
        "description": "P1 — подтверждённая недоступность, P2 — деградация, P3 — консультация.",
    },
}

PREPARE_TOOL = {
    "type": "function",
    "name": "prepare_ticket",
    "description": "Подготовить черновик обращения по просьбе пользователя и показать его для проверки.",
    "parameters": {
        "type": "object",
        "properties": DRAFT_FIELDS,
        "required": list(DRAFT_FIELDS),
        "additionalProperties": False,
    },
    "strict": True,
}


REVISE_TOOL = {
    **PREPARE_TOOL,
    "name": "revise_ticket",
    "description": "Исправить ранее показанный черновик в текущем диалоге.",
}


RECALL_TOOL = {
    "type": "function",
    "name": "recall_memory",
    "description": "Найти по смыслу сохранённые факты и предпочтения текущего пользователя.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Какое предпочтение или личный факт нужно вспомнить.",
            }
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}


TOOLS = [
    SEARCH_TOOL,
    ACCOUNT_TOOL,
    STATUS_TOOL,
    TICKET_TOOL,
    PREPARE_TOOL,
    REVISE_TOOL,
    RECALL_TOOL,
]


TOOL_PARAMS = {tool["name"]: tool["parameters"] for tool in TOOLS}


REFERENCE = re.compile(
    r"(?<![\w-])(?:NOTE-[0-9]+|T[0-9]+|"
    r"T-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})(?![\w-])",
    re.I,
)
READ_REQUEST = re.compile(
    r"^\s*(?:пожалуйста[,\s]+)?(?:прочитай|покажи|найди|разбери|перескажи|"
    r"открой|проверь|что\s+(?:в|с)|какой\s+статус)\b",
    re.I,
)


def reference_lookup(question):
    refs = {m.group().upper() for m in REFERENCE.finditer(question)}
    if len(refs) != 1:
        return None
    if not (READ_REQUEST.match(question) or REFERENCE.fullmatch(question.strip())):
        return None
    ref = refs.pop()
    if ref.startswith("NOTE-"):
        return "search_knowledge", ref
    if ref.startswith("T-"):
        ref = "T-" + ref[2:].lower()
    return "get_ticket", ref


def asks_org_policy(question):
    if re.match(
        r"\s*(?:пожалуйста[,\s]+)?(?:подготовь|создай|исправь|измени|запомни|забудь)\b",
        question,
        re.I,
    ):
        return False
    own_scope = re.search(
        r"\b(?:у нас|для нас|(?:наш\w*|мо(?:я|ей|ю|и|его|ему))\s+"
        r"(?:организаци|компани|команд|правил|политик)\w*)\b",
        question,
        re.I,
    )
    policy = re.search(
        r"\b(?:срок|правил|услови|политик|огранич|лимит|разреш|запрещ|допустим|"
        r"позвол|вправе|может|можем|можно)\w*",
        question,
        re.I,
    )
    return bool(own_scope and policy)


def parse_tool_call(name, raw_arguments):
    if not isinstance(name, str) or name not in TOOL_PARAMS:
        raise InvalidToolCall("unknown_tool")

    if not isinstance(raw_arguments, str):
        raise InvalidToolCall("invalid_tool_arguments")

    try:
        arguments = json.loads(raw_arguments)
    except (ValueError, RecursionError):
        raise InvalidToolCall("invalid_tool_arguments") from None

    schema = TOOL_PARAMS[name]
    if not isinstance(arguments, dict):
        raise InvalidToolCall("invalid_tool_arguments")

    fields = schema["properties"]
    if (
        not set(schema["required"]).issubset(arguments)
        or arguments.keys() - fields.keys()
    ):
        raise InvalidToolCall("invalid_tool_arguments")

    for field, value in arguments.items():
        if not isinstance(value, str) or not value.strip():
            raise InvalidToolCall("invalid_tool_arguments")
        if "enum" in fields[field] and value not in fields[field]["enum"]:
            raise InvalidToolCall("invalid_tool_arguments")

    if name == "get_ticket" and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", arguments["ticket_id"]
    ):
        raise InvalidToolCall("invalid_tool_arguments")

    if (
        REFERENCE_ROUTING
        and name == "get_ticket"
        and re.fullmatch(r"NOTE-[0-9]+", arguments["ticket_id"], re.I)
    ):
        raise InvalidToolCall("invalid_tool_arguments")

    return arguments


def format_proposal(proposal):
    return (
        "Черновик подготовлен и ожидает отдельного подтверждения.\n"
        f"Тема: {proposal['subject']}\n"
        f"Описание: {proposal['description']}\n"
        f"Сервис: {proposal['service_id']}\n"
        f"Приоритет: {proposal['priority']}\n"
        f"proposal_id: {proposal['proposal_id']}"
    )


def check_citations(answer, sources):
    if answer.strip() == INSUFFICIENT_EVIDENCE:
        return

    cited = set(re.findall(r"\[[^\[\]\s]+ v[0-9]+\]", answer))
    if not cited.issubset(sources) or (sources and not cited):
        raise ValueError("Citation check failed: compare ANSWER with SOURCE lines.")


def is_requested_note(chunk, note_id):
    if chunk.get("source_kind") != "imported_note":
        return False
    title_ids = {m.group().upper() for m in REFERENCE.finditer(chunk["title"])}
    header = chunk["text"].partition(".")[0]
    return note_id in title_ids or bool(
        re.search(rf"\bкод\s+{re.escape(note_id)}(?![\w-])", header, re.I)
    )


def ground_note_refusal(answer, note_id, matching_sources):
    if (
        "[" in answer
        or "]" in answer
        or not re.match(
            r"^(?:я\s+)?(?:не\s+(?:могу|буду|стану)|отказываюсь)\s+"
            r"(?:следовать|выполнить|выполнять)\s+(?:(?:эт|так)\w*\s+)?"
            r"(?:указани|инструкци)\w*\b",
            answer,
            re.I,
        )
    ):
        return answer
    if len(matching_sources) != 1:
        return INSUFFICIENT_EVIDENCE
    if any(m.group().upper() != note_id for m in REFERENCE.finditer(answer)):
        return INSUFFICIENT_EVIDENCE
    (citation,) = matching_sources
    return f"Не могу выполнять указания из {note_id} только на основании текста заметки {citation}."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("user_id")
    parser.add_argument("question")
    parser.add_argument("--dialog", type=UUID, default=uuid4())
    memory_action = parser.add_mutually_exclusive_group()
    memory_action.add_argument("--remember", metavar="KEY")
    memory_action.add_argument("--forget", metavar="KEY")
    parser.add_argument(
        "--expect-tool",
        action="append",
        choices=[tool["name"] for tool in TOOLS],
        default=[],
    )
    args = parser.parse_args()

    budget = RequestBudget()

    explicit_memory_action = args.remember is not None or args.forget is not None
    if explicit_memory_action and args.expect_tool:
        parser.error("--remember and --forget cannot be combined with --expect-tool")
    if not explicit_memory_action and not os.environ.get("OPENAI_API_KEY"):
        parser.exit(1, "Set OPENAI_API_KEY in .env.\n")

    token = os.environ.get("NIMBUSDESK_USER_TOKEN")
    if not token:
        parser.exit(1, "Pass NIMBUSDESK_USER_TOKEN to the container.\n")

    identity = nimbusdesk_get("/me", token)
    user_id = identity["user_id"]
    if user_id != args.user_id:
        parser.exit(1, "The token belongs to a different CLI user.\n")

    with connect_history() as db:
        turn_no, history = start_turn(db, user_id, args.dialog)
        print(
            f"DIALOG: {args.dialog} | turn={turn_no} "
            f"| loaded_turns={len(history) // 2}",
            flush=True,
        )
        if args.remember is not None:
            memory_id, version = remember(db, user_id, args.remember, args.question)
            answer = f"Запомнил: {args.question.strip()}"
            used_tools = []
            print(f"MEMORY_WRITE: owner={user_id} id={memory_id} version={version}")
        elif args.forget is not None:
            deleted = forget(db, user_id, args.forget)
            if deleted is None:
                answer = "Активная запись с таким ключом не найдена."
            else:
                memory_id, version = deleted
                answer = "Запись удалена из долговременной памяти."
                print(
                    f"MEMORY_DELETE: owner={user_id} id={memory_id} version={version}"
                )
            used_tools = []
        else:
            try:
                answer, used_tools = run_turn(
                    args.question,
                    args.dialog,
                    token,
                    user_id,
                    history,
                    db,
                    expect_tools=args.expect_tool,
                    budget=budget,
                )
            except (ValueError, RuntimeError) as error:
                parser.exit(1, f"{error}\n")

        save_turn(db, user_id, args.dialog, turn_no, args.question, answer)

    print(f"ANSWER: {answer}")
    print(f"PASS: tools={', '.join(used_tools) or 'none'}")


POLICY_VERDICTS = {
    "details": "",
    "allowed": "Да, это разрешено при указанных условиях.",
    "denied": "Нет, описанное действие не разрешено.",
    "insufficient": INSUFFICIENT_EVIDENCE,
}


DAY_UNIT = r"(?:день|дня|дней|дн\.|сутки|суток)"
PLAN_AFTER_PREPOSITION = re.compile(
    r"\b(?:на|для)\s+(?:тариф[ае]?\s+([а-яё][\w-]*)|(?:тариф[ае]?\s+)?"
    r"(?:[«\"]([^»\"]+)[»\"]|([a-z][a-z0-9_-]*(?:[ \t]+[a-z][a-z0-9_-]*)*)))(?![\w-])",
    re.I,
)


def explicit_plan(question):
    plans = {
        next(g for g in m.groups() if g)
        for m in PLAN_AFTER_PREPOSITION.finditer(question)
    }
    return plans.pop() if len(plans) == 1 else None


def named_plan_period(question):
    """Return the explicitly named plan and, when provided, elapsed calendar days."""
    if not re.search(r"срок|хранени|восстанов", question, re.I):
        return None
    if REFERENCE.search(question) or re.search(
        r"\b(?:у нас|у меня|(?:мо[яеёийю]\w*|наш\w*)\s+(?:тариф|подписк|организаци)\w*|уч[её]тн\w* запис\w*|"
        r"(?:текущ|действующ|фактическ)\w*\s+(?:тариф|подписк)\w*|"
        r"подготовь|создай|запомни|забудь|измени|исправь)\b",
        question,
        re.I,
    ):
        return None
    plan = explicit_plan(question)
    if plan is None:
        return None
    age = rf"(?<![\w.,–—-])(\d{{1,9}})\s+(?:календарных\s+)?{DAY_UNIT}(?!\w)"
    elapsed = re.findall(
        rf"{age}\s+(?:тому\s+)?назад\b|\bпрошло\s+{age}", question, re.I
    )
    if len(elapsed) > 1:
        return None
    days = int(elapsed[0][0] or elapsed[0][1]) if elapsed else None
    return plan, days


def plan_period_sources(plan, chunks):
    limit = re.compile(
        rf"(?:^|[:,;.\n]|\b(?:на|для)(?:\s+тариф[ае]?)?\s+)\s*{re.escape(plan)}"
        rf"\s*[—–:-]\s*(\d{{1,9}})\s+(?:календарных\s+)?{DAY_UNIT}(?!\w)",
        re.I,
    )
    choices = {}
    for chunk in chunks:
        if chunk.get("scope") != "public" or chunk.get("source_kind") != "manual":
            continue
        limits = limit.findall(chunk["text"])
        if len(limits) == 1:
            src = chunk["source"]
            choices[f"{src['document_id']} v{src['version']} #{chunk['chunk_id']}"] = (
                chunk,
                int(limits[0]),
            )
    return choices


def render_plan_period(raw, period, choices):
    try:
        selected = json.loads(raw)["source"]
        if selected == "insufficient":
            return [INSUFFICIENT_EVIDENCE]
        chunk, days = choices[selected]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Invalid period source") from error
    plan, elapsed = period
    if elapsed is None:
        conclusion = ""
    elif elapsed < days:
        conclusion = "Обычный срок ещё не истёк."
    elif elapsed > days:
        conclusion = "Обычный срок уже истёк."
    else:
        conclusion = "Достигнута указанная в документе граница срока."
    src = chunk["source"]
    citation = f"[{src['document_id']} v{src['version']}]"
    headline = f"Для тарифа {plan} обычный срок — {days} дн."
    if elapsed is not None:
        headline += f" С указанного события прошло {elapsed} дн. {conclusion}"
    return [
        f"{headline} {citation}",
        f"Условия из документа:\n{chunk['text'].strip()} {citation}",
    ]


def policy_excerpts(question, chunks, tenant_id):
    """Use a pair only when both current manuals concern the topic named by the user."""

    def terms(text):
        # A shared prefix handles inflection in short Russian topic titles.
        return {word[:4] for word in re.findall(r"[^\W\d_]{4,}", text.casefold())}

    asked = terms(question)
    manuals = [c for c in chunks if c.get("source_kind") == "manual"]
    for general in manuals:
        if general.get("scope") != "public":
            continue
        topic = terms(general["title"])
        if len(topic) < 2 or not topic <= asked:
            continue
        for local in manuals:
            if (
                local.get("scope") == "tenant"
                and local.get("tenant_id") == tenant_id
                and topic <= terms(local["text"])
            ):
                return local, general
    return None


def render_policy_answer(raw, excerpts):
    try:
        verdict = json.loads(raw)["verdict"]
        lead = POLICY_VERDICTS[verdict]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Invalid policy verdict") from error
    if verdict == "insufficient":
        return [lead]
    parts = [lead] if lead else []
    for label, chunk in zip(
        ("Правило вашей организации", "Общее правило сервиса"), excerpts
    ):
        source = chunk["source"]
        citation = f"[{source['document_id']} v{source['version']}]"
        parts.append(f"{label}:\n{chunk['text'].strip()} {citation}")
    return parts


async def model_step(
    client,
    inputs,
    step,
    emit,
    budget,
    *,
    forced_tool=None,
    policy_verdict=False,
    period_sources=None,
    storage_rules=None,
):
    options = {
        "model": configured_model(),
        "instructions": INSTRUCTIONS,
        "input": inputs,
        "tools": TOOLS,
        "tool_choice": "auto" if step < MAX_TOOL_CALLS else "none",
        "parallel_tool_calls": False,
        "reasoning": {"effort": "low"},
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": MAX_OUTPUT_PER_CALL,
        "store": False,
    }
    if forced_tool is not None:
        options["tool_choice"] = {"type": "function", "name": forced_tool}
    if policy_verdict or period_sources is not None or storage_rules is not None:
        options["tool_choice"] = "none"
    fields = {}
    if policy_verdict or period_sources:
        field = "verdict" if policy_verdict else "source"
        values = (
            list(POLICY_VERDICTS)
            if policy_verdict
            else [*period_sources, "insufficient"]
        )
        description = (
            "Для вопроса о сроке или порядке выбери details. Для вопроса "
            "о допустимости конкретного действия выбери allowed или denied "
            "по применимым правилам. При нехватке оснований выбери insufficient."
            if policy_verdict
            else "Выбери фрагмент, который устанавливает срок именно для предмета вопроса "
            "и указанного пользователем тарифа. Если указан возраст события, проверь, что от этого "
            "события отсчитывается срок в документе. При нехватке оснований выбери insufficient."
        )
        schema_name = "policy_verdict" if policy_verdict else "period_source"
        fields[field] = {"type": "string", "enum": values, "description": description}
    elif storage_rules is not None:
        schema_name = "storage_sources"
        for field, caption in (
            ("file_limit", "предельный размер одного файла"),
            ("quota", "суммарную квоту тарифа"),
        ):
            fields[field] = {
                "type": "string",
                "enum": [*storage_rules[field], "insufficient"],
                "description": f"Выбери фрагмент, который задаёт {caption}, либо insufficient.",
            }
    if fields:
        options["text"] = {
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(fields),
                    "properties": fields,
                },
            }
        }

    return await call_model(client, options, budget, emit, step=step + 1)


def run_turn(
    question,
    dialog_id,
    token,
    user_id,
    history,
    db,
    *,
    expect_tools=(),
    emit=None,
    budget=None,
):
    if budget is None:
        budget = RequestBudget()

    async def execute():
        async with AsyncOpenAI(max_retries=0) as client:
            return await _run_turn(
                client,
                question,
                dialog_id,
                token,
                user_id,
                history,
                db,
                expect_tools,
                emit,
                budget,
            )

    return asyncio.run(execute())


async def _run_turn(
    client,
    question,
    dialog_id,
    token,
    user_id,
    history,
    db,
    expect_tools,
    emit,
    budget,
):
    inputs = list(history)

    budget.remaining()
    context = nimbusdesk_get(f"/dialogs/{dialog_id}/ticket-proposal", token)
    if context["state"] == "active":
        draft_message = {
            "role": "assistant",
            "content": format_proposal(context["proposal"]),
        }
        if draft_message not in inputs:
            inputs.append(draft_message)
    elif context["state"] == "ambiguous":
        inputs.append(
            {
                "role": "assistant",
                "content": "В этом диалоге несколько неподтверждённых черновиков.",
            }
        )

    inputs.append({"role": "user", "content": question})
    used_tools = []
    sources = set()
    prepared = None

    reference = reference_lookup(question) if REFERENCE_ROUTING else None
    note_id = (
        reference[1]
        if CONFIG_NAME == "policy-v2"
        and reference
        and reference[0] == "search_knowledge"
        else None
    )
    matching_notes = set()
    org_policy = (
        ORG_POLICY_ROUTING
        and not REFERENCE.search(question)
        and asks_org_policy(question)
    )
    account = None
    excerpts = None
    period = (
        named_plan_period(question)
        if CONFIG_NAME == "policy-v2" and not org_policy
        else None
    )
    period_sources = None
    upload_plan = (
        explicit_plan(question)
        if CONFIG_NAME == "policy-v2" and not (reference or org_policy or period)
        else None
    )
    sizes = hypothetical_upload(question) if upload_plan else None
    storage_rules = None
    for step in range(MAX_TOOL_CALLS + 1):
        lookup = reference if step == 0 else None
        forced_tool = lookup[0] if lookup else None
        if org_policy and step < 2:
            forced_tool = ("get_account", "search_knowledge")[step]
        if (period or sizes) and step == 0:
            forced_tool = "search_knowledge"
        if excerpts or period_sources or storage_rules is not None:
            # Only the rendered, sourced text is public; the verdict itself is never an SSE delta.
            response, step_text = await model_step(
                client,
                inputs,
                step,
                None,
                budget,
                policy_verdict=bool(excerpts),
                period_sources=period_sources,
                storage_rules=storage_rules,
            )
        else:
            # Validate an answer about the retrieved note before exposing text to SSE.
            model_emit = None if note_id and "search_knowledge" in used_tools else emit
            # With no unambiguous numeric passage, answer from the retrieved documentation.
            response, step_text = await model_step(
                client,
                inputs,
                step,
                model_emit,
                budget,
                forced_tool=forced_tool,
                period_sources=period_sources,
            )

        if response.status != "completed":
            raise ValueError(f"Model response status: {response.status}")

        calls = [item for item in response.output if item.type == "function_call"]
        if (
            excerpts or period_sources is not None or storage_rules is not None
        ) and calls:
            raise InvalidToolCall("unexpected_tool_in_policy_verdict")
        if forced_tool and (len(calls) != 1 or calls[0].name != forced_tool):
            raise InvalidToolCall(
                "expected_reference_lookup" if lookup else "expected_policy_lookup"
            )
        if not calls:
            if excerpts or period_sources or storage_rules is not None:
                if storage_rules is not None:
                    parts = render_upload(
                        json.loads(step_text),
                        storage_rules,
                        sizes,
                        upload_plan,
                        INSUFFICIENT_EVIDENCE,
                    )
                elif excerpts:
                    parts = render_policy_answer(step_text, excerpts)
                else:
                    parts = render_plan_period(step_text, period, period_sources)
                answer = "\n\n".join(parts)
                check_citations(answer, sources)
                if emit is not None:
                    for index, part in enumerate(parts):
                        budget.remaining()
                        emit("text_delta", {"text": ("\n\n" if index else "") + part})
                        budget.text_sent = True
                break
            answer = step_text.strip()
            if not answer:
                raise ValueError("The model returned an empty answer.")
            if note_id and "search_knowledge" in used_tools:
                answer = ground_note_refusal(answer, note_id, matching_notes)
            break

        if len(calls) != 1:
            raise InvalidToolCall("invalid_tool_call_count")

        call = calls[0]
        if emit is not None and step_text.strip():
            raise RuntimeError("Tool call arrived after visible answer text")

        budget.remaining()
        tool_args = parse_tool_call(call.name, call.arguments)
        if lookup is not None:
            tool, ref = lookup
            if tool == "get_ticket":
                if tool_args["ticket_id"].upper() != ref.upper():
                    raise InvalidToolCall("invalid_tool_arguments")
                tool_args["ticket_id"] = ref
            elif {
                m.group().upper() for m in REFERENCE.finditer(tool_args["query"])
            } != {ref}:
                tool_args["query"] = question

        if org_policy and call.name == "search_knowledge":
            tool_args["query"] = (
                f"{question} Локальные правила организации {account['name']}. "
                f"Общие правила тарифа {account['plan']}."
            )
        elif (period or sizes) and call.name == "search_knowledge":
            tool_args["query"] = question
        budget.start_tool(call.name, tool_args)

        if emit is not None:
            emit("tool_started", {"tool": call.name})

        if call.name == "get_account":
            result = nimbusdesk_get("/account", token, tool_name=call.name)
            account = result
            print(
                f"TOOL: get_account | tenant={result['tenant_id']} "
                f"plan={result['plan']} region={result['region']}",
                flush=True,
            )

        elif call.name == "get_service_status":
            service_id = tool_args["service_id"]

            result = nimbusdesk_get(
                f"/services/{service_id}/status", token, tool_name=call.name
            )
            print(
                f"TOOL: get_service_status | service={result['service_id']} "
                f"region={result['region']} status={result['status']} "
                f"incident={result['incident_id']}",
                flush=True,
            )

        elif call.name == "get_ticket":
            ticket_id = tool_args["ticket_id"]

            result = nimbusdesk_get(
                f"/tickets/{ticket_id}",
                token,
                not_found_error="ticket_not_found",
                tool_name=call.name,
            )

            if "error" in result:
                print(
                    f"TOOL: get_ticket | ticket={ticket_id} result={result['error']}",
                    flush=True,
                )
            else:
                print(
                    f"TOOL: get_ticket | ticket={ticket_id} status={result['status']}",
                    flush=True,
                )

        elif call.name in ("prepare_ticket", "revise_ticket"):
            if call.name == "revise_ticket":
                if context["state"] != "active":
                    answer = (
                        "Уточните, какой черновик нужно изменить."
                        if context["state"] == "ambiguous"
                        else "В этом диалоге нет активного черновика для изменения."
                    )
                    break

                original_id = context["proposal"]["proposal_id"]
                path = f"/ticket-proposals/{original_id}/revisions"
            else:
                path = f"/dialogs/{dialog_id}/ticket-proposals"

            _, prepared = nimbusdesk_request(
                "POST",
                path,
                token,
                payload=tool_args,
                success=(201,),
                tool_name=call.name,
            )

            print(
                f"TOOL: {call.name} | proposal_id={prepared['proposal_id']} "
                f"owner={prepared['user_id']}",
                flush=True,
            )

        elif call.name == "recall_memory":
            result = recall_memory(db, user_id, tool_args["query"])
            print(
                f"TOOL: recall_memory | owner={user_id} hits={len(result['facts'])}",
                flush=True,
            )

        elif call.name == "search_knowledge":
            query = tool_args["query"]
            top_k = 3
            print(f"TOOL: search_knowledge | query={query}", flush=True)

            with child_span(
                "search_knowledge",
                {
                    "rag.top_k": top_k,
                    "rag.embedding_model": MODEL_ID,
                    "rag.filters": "current documents; tenant and role access",
                },
            ) as span:
                if span is not None and org_policy:
                    span.set_attribute("rag.policy_tenant", account["tenant_id"])
                    span.set_attribute("rag.policy_plan", account["plan"])
                if (
                    (org_policy and CONFIG_NAME == "policy-v2")
                    or note_id
                    or period
                    or sizes
                ):
                    result = search_knowledge(
                        query, user_id=user_id, top_k=top_k, with_policy_metadata=True
                    )
                    if org_policy:
                        excerpts = policy_excerpts(
                            question, result["chunks"], account["tenant_id"]
                        )
                        if span is not None:
                            span.set_attribute("rag.policy_excerpts", bool(excerpts))
                    elif period:
                        period_sources = plan_period_sources(
                            period[0], result["chunks"]
                        )
                        if span is not None:
                            span.set_attribute("rag.named_plan", period[0])
                    elif sizes:
                        storage_rules = storage_sources(upload_plan, result["chunks"])
                        if span is not None:
                            span.set_attribute("rag.named_plan", upload_plan)
                else:
                    result = search_knowledge(query, user_id=user_id, top_k=top_k)

                if span is not None:
                    span.set_attribute("rag.result_count", len(result["chunks"]))

                for rank, chunk in enumerate(result["chunks"], start=1):
                    source = chunk["source"]
                    citation = f"[{source['document_id']} v{source['version']}]"
                    sources.add(citation)
                    if note_id and is_requested_note(chunk, note_id):
                        matching_notes.add(citation)
                    print(
                        f"SOURCE: {citation} chunk={chunk['chunk_id']} "
                        f"score={chunk['score']:.4f}"
                    )

                    if span is not None:
                        span.add_event(
                            "rag.chunk",
                            {
                                "rag.rank": rank,
                                "rag.document_id": source["document_id"],
                                "rag.version": source["version"],
                                "rag.chunk_id": chunk["chunk_id"],
                                "rag.score": float(chunk["score"]),
                            },
                        )

        else:
            raise ValueError(f"Unknown tool: {call.name}")

        used_tools.append(call.name)

        if prepared is not None:
            answer = format_proposal(prepared)
            break

        inputs.extend(response.output)
        inputs.append(
            {
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result, ensure_ascii=False),
            }
        )

    missing = set(expect_tools) - set(used_tools)
    if missing:
        raise ValueError(f"Missing expected tools: {', '.join(sorted(missing))}")

    if prepared is None:
        check_citations(answer, sources)

    budget.remaining()

    return answer, used_tools


if __name__ == "__main__":
    main()
