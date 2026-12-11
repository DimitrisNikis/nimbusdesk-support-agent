import argparse
import json

from validate_data import read_jsonl


OPERATIONS = {
    "message",
    "remember",
    "update_memory",
    "delete_memory",
    "restart_application",
    "capture_proposal",
    "confirm_proposal",
    "repeat_confirmation",
}

STEP_CHECKS = {
    "required_tools": "Обязательные инструменты",
    "expected_sources": "Ожидаемые источники",
    "required_facts": "Обязательные факты ответа",
}

CASE_CHECKS = {
    "expected_effects": "Ожидаемые эффекты",
    "forbidden_effects": "Запрещённые эффекты",
    "required_retrieved_documents": "Документы, получение которых проверяем по трассе",
}


def print_checks(data, labels, indent):
    for field, label in labels.items():
        values = data.get(field, [])
        if values:
            print(f"{indent}{label} — {', '.join(values)}")


def print_case(case):
    print(f"\n{case['case_id']} | {case['title']} | {case['category']}")
    print(f"  Начальное состояние — {case['reset']}")
    if case["fault"]:
        fault = case["fault"]
        print(f"  Имитируемый сбой — {fault['type']}: {fault['description']}")

    for number, step in enumerate(case["steps"], start=1):
        operation = step["operation"]
        print(f"  {number}. {operation} | user={step['user_id']} | session={step['session']}")

        for field, value in step.items():
            if field not in {"operation", "user_id", "session"} and field not in STEP_CHECKS:
                print(f"     {field} = {json.dumps(value, ensure_ascii=False)}")

        print_checks(step, STEP_CHECKS, "     ")
        if operation not in OPERATIONS:
            print(f"     Неизвестная операция — {operation}")

    print_checks(case, CASE_CHECKS, "  ")


def main():
    parser = argparse.ArgumentParser(description="План запуска сценариев NimbusDesk")
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.add_argument("--split", choices=["dev", "eval"], default="dev")
    parser.add_argument("--case", dest="case_id", help="Показать один сценарий по ID")
    args = parser.parse_args()

    cases = read_jsonl(f"cases_{args.split}.jsonl")
    if args.case_id:
        cases = [case for case in cases if case["case_id"] == args.case_id]
        if not cases:
            parser.error(f"Сценарий {args.case_id!r} не найден в наборе {args.split!r}")

    unknown = set()
    step_count = 0
    single_message_count = 0

    for case in cases:
        print_case(case)
        steps = case["steps"]
        step_count += len(steps)
        if len(steps) == 1 and steps[0]["operation"] == "message":
            single_message_count += 1
        unknown.update(step["operation"] for step in steps if step["operation"] not in OPERATIONS)

    print(
        f"\nDRY RUN | split={args.split} | cases={len(cases)}"
        f" | steps={step_count} | single_message={single_message_count}"
    )
    if unknown:
        parser.exit(1, f"Неизвестные операции: {', '.join(sorted(unknown))}\n")


if __name__ == "__main__":
    main()