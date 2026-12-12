from uuid import uuid4

from history import connect_history, save_turn, start_turn


def exchange(user_id, dialog_id, question, answer):
    with connect_history() as db:
        turn_no, history = start_turn(db, user_id, dialog_id)
        save_turn(db, user_id, dialog_id, turn_no, question, answer)
    return turn_no, history


shared_id = uuid4()
other_id = uuid4()

question = "Можно ли на Team загрузить файл ровно 1024 МиБ?"
answer = "Да, граница включена."

turn, history = exchange("alice", shared_id, question, answer)
assert (turn, history) == (1, []), (turn, history)

turn, history = exchange("alice", other_id, "Как открыть настройки?", "Через меню.")
assert (turn, history) == (1, []), (turn, history)
print("PASS: Alice's new dialog starts with empty history")

turn, history = exchange("boris", shared_id, "Какой у нас тариф?", "Business.")
assert (turn, history) == (1, []), (turn, history)
print("PASS: Boris cannot see Alice's history with the same dialog_id")

turn, history = exchange(
    "alice", shared_id, "А если файл чуть больше?", "Он превысит лимит."
)
assert turn == 2, turn
assert history == [
    {"role": "user", "content": question},
    {"role": "assistant", "content": answer},
], history
print("PASS: Alice sees exactly her previous turn in the original dialog")
