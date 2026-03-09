import json
from datetime import datetime
from pathlib import Path
from typing import Any

TODO_FILE = Path("todos.json")


def load_todos() -> list[dict[str, Any]]:
    try:
        if not TODO_FILE.exists():
            return []

        with TODO_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return data

        return []
    except (json.JSONDecodeError, OSError):
        return []


def save_todos(todos: list[dict[str, Any]]) -> None:
    with TODO_FILE.open("w", encoding="utf-8") as f:
        json.dump(todos, f, indent=2, ensure_ascii=False)


def add_todo(item: str) -> str:
    item = (item or "").strip()
    if not item:
        return "Error: 'item' cannot be empty"

    try:
        todos = load_todos()
        todos.append(
            {
                "item": item,
                "completed": False,
                "created_at": datetime.now().isoformat(),
            }
        )
        save_todos(todos)
        return f"Todo item '{item}' added successfully"
    except Exception as e:
        return f"Error: {e}"


def remove_todo(number: int) -> str:
  todos = load_todos()
  if 1 <= number <= len(todos):
    removed = todos.pop(number - 1)
    save_todos(todos)
    return f"Removed: {removed}" 
  else:
    return f"Invalid todo number. You have {len(todos)} items."

def list_todos() -> str:
    try:
        todos = load_todos()
        if not todos:
            return "No todos found"

        lines = []
        for i, todo in enumerate(todos, start=1):
            item = str(todo.get("item", "Untitled"))
            completed = bool(todo.get("completed", False))
            status = "✅" if completed else "•"
            lines.append(f"{i}. {status} {item}")

        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"

def mark_completed(number: int) -> str:
  todos = load_todos()
  if 1 <= number <= len(todos):
    todos[number - 1]["completed"] = True
    save_todos(todos)
    return f"Marked as completed: {todos[number - 1]['item']}"
  else:
    return f"Invalid todo number. You have {len(todos)} items."

TOOL_FUNCTIONS = {
  "add_todo": add_todo,
  "mark_completed": mark_completed,
  "list_todos": list_todos,
  "remove_todo": remove_todo
}