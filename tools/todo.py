import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, cast

TODO_FILE = Path("todos.json")


def _generate_unique_3_digit_id(existing_ids: set[int]) -> int:
    for _ in range(1000):
        candidate = random.randint(100, 999)
        if candidate not in existing_ids:
            return candidate
    raise ValueError("Unable to generate a unique 3-digit id")


def _normalize_todo(raw: dict[str, Any], existing_ids: set[int]) -> dict[str, Any]:
    now_iso = datetime.now().isoformat()
    created_at = str(raw.get("created_at") or now_iso)
    date = str(raw.get("date") or now_iso)
    todo_text = str(raw.get("todo") or raw.get("item") or "").strip()
    completed = bool(raw.get("completed", False))
    note = str(raw.get("note") or "")
    project = str(raw.get("project") or "")
    priority = str(raw.get("priority") or "medium").strip().lower()
    if priority not in {"low", "medium", "high"}:
        priority = "medium"

    todo_id_raw = raw.get("id")

    normalized_id: int
    if (
        isinstance(todo_id_raw, int)
        and 100 <= todo_id_raw <= 999
        and todo_id_raw not in existing_ids
    ):
        normalized_id = cast(int, todo_id_raw)
    else:
        normalized_id = _generate_unique_3_digit_id(existing_ids)

    existing_ids.add(normalized_id)

    return {
        "id": normalized_id,
        "todo": todo_text,
        "project": project,
        "completed": completed,
        "priority": priority,
        "note": note,
        "date": date,
        "created_at": created_at,
    }


def load_todos() -> list[dict[str, Any]]:
    try:
        if not TODO_FILE.exists():
            return []

        with TODO_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            normalized: list[dict[str, Any]] = []
            existing_ids: set[int] = set()
            for raw in data:
                if not isinstance(raw, dict):
                    continue
                normalized.append(_normalize_todo(raw, existing_ids))
            return normalized

        return []
    except (json.JSONDecodeError, OSError):
        return []


def save_todos(todos: list[dict[str, Any]]) -> None:
    with TODO_FILE.open("w", encoding="utf-8") as f:
        json.dump(todos, f, indent=2, ensure_ascii=False)


def _find_todo_index_by_id(todos: list[dict[str, Any]], todo_id: int) -> int | None:
    for index, todo in enumerate(todos):
        if todo.get("id") == todo_id:
            return index
    return None


def add_todo(
    item: str,
    project: str = "",
    priority: str = "medium",
    note: str = "",
) -> str:
    item = (item or "").strip()
    if not item:
        return "Error: 'item' cannot be empty"
    normalized_priority = (priority or "medium").strip().lower()
    if normalized_priority not in {"low", "medium", "high"}:
        return "Error: 'priority' must be one of: low, medium, high"

    try:
        todos = load_todos()
        now_iso = datetime.now().isoformat()
        existing_ids = {todo["id"] for todo in todos if isinstance(todo.get("id"), int)}
        new_id = _generate_unique_3_digit_id(existing_ids)
        todos.append(
            {
                "id": new_id,
                "todo": item,
                "project": (project or "").strip(),
                "completed": False,
                "priority": normalized_priority,
                "note": (note or "").strip(),
                "date": now_iso,
                "created_at": now_iso,
            }
        )
        save_todos(todos)
        return f"Todo item '{item}' added successfully with id {new_id}"
    except Exception as e:
        return f"Error: {e}"


def remove_todo(todo_id: int) -> str:
    todos = load_todos()
    index = _find_todo_index_by_id(todos, todo_id)
    if index is not None:
        removed = todos.pop(index)
        save_todos(todos)
        return f"Removed: {removed}"
    return f"Invalid todo id {todo_id}. Use list_todos to get valid ids."


def list_todos(
    project: str | None = None,
    completed: bool | None = None,
    query: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> str:
    try:
        todos = load_todos()
        if not todos:
            return "No todos found"

        filtered = todos

        if project is not None:
            project_filter = project.strip().lower()
            filtered = [
                todo
                for todo in filtered
                if str(todo.get("project") or "").strip().lower() == project_filter
            ]

        if completed is not None:
            filtered = [todo for todo in filtered if bool(todo.get("completed", False)) == completed]

        if query is not None:
            q = query.strip().lower()
            filtered = [
                todo
                for todo in filtered
                if q in str(todo.get("todo") or "").lower() or q in str(todo.get("note") or "").lower()
            ]

        parsed_date_from = None
        parsed_date_to = None
        if date_from:
            try:
                parsed_date_from = datetime.fromisoformat(date_from)
            except ValueError:
                return "Error: 'date_from' must be ISO format (e.g. 2026-03-09T13:49:32)"
        if date_to:
            try:
                parsed_date_to = datetime.fromisoformat(date_to)
            except ValueError:
                return "Error: 'date_to' must be ISO format (e.g. 2026-03-09T13:49:32)"

        if parsed_date_from or parsed_date_to:
            date_filtered: list[dict[str, Any]] = []
            for todo in filtered:
                raw_date = str(todo.get("date") or "")
                try:
                    todo_date = datetime.fromisoformat(raw_date)
                except ValueError:
                    continue
                if parsed_date_from and todo_date < parsed_date_from:
                    continue
                if parsed_date_to and todo_date > parsed_date_to:
                    continue
                date_filtered.append(todo)
            filtered = date_filtered

        if not filtered:
            return "No todos found for the given filters"

        lines = []
        for todo in filtered:
            item = str(todo.get("todo") or todo.get("item") or "Untitled")
            completed = bool(todo.get("completed", False))
            status = "[x]" if completed else "[ ]"
            todo_id = todo.get("id")
            todo_project = str(todo.get("project") or "")
            todo_priority = str(todo.get("priority") or "medium")
            lines.append(
                f"id={todo_id} {status} {item} (project: {todo_project}, priority: {todo_priority})"
            )

        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def mark_completed(todo_id: int) -> str:
    todos = load_todos()
    index = _find_todo_index_by_id(todos, todo_id)
    if index is not None:
        todos[index]["completed"] = True
        save_todos(todos)
        item = todos[index].get("todo") or todos[index].get("item") or "Untitled"
        return f"Marked as completed: {item}"
    return f"Invalid todo id {todo_id}. Use list_todos to get valid ids."


def edit_todo(
    todo_id: int,
    todo: str | None = None,
    project: str | None = None,
    completed: bool | None = None,
    priority: str | None = None,
    note: str | None = None,
    date: str | None = None,
) -> str:
    todos = load_todos()
    index = _find_todo_index_by_id(todos, todo_id)
    if index is None:
        return f"Invalid todo id {todo_id}. Use list_todos to get valid ids."

    has_updates = any(value is not None for value in [todo, project, completed, priority, note, date])
    if not has_updates:
        return "Error: provide at least one field to update"

    target = todos[index]

    if todo is not None:
        todo_text = todo.strip()
        if not todo_text:
            return "Error: 'todo' cannot be empty"
        target["todo"] = todo_text

    if project is not None:
        target["project"] = project.strip()

    if completed is not None:
        target["completed"] = bool(completed)

    if priority is not None:
        normalized_priority = priority.strip().lower()
        if normalized_priority not in {"low", "medium", "high"}:
            return "Error: 'priority' must be one of: low, medium, high"
        target["priority"] = normalized_priority

    if note is not None:
        target["note"] = note.strip()

    if date is not None:
        try:
            datetime.fromisoformat(date)
        except ValueError:
            return "Error: 'date' must be ISO format (e.g. 2026-03-09T13:49:32)"
        target["date"] = date

    save_todos(todos)
    return f"Updated todo id {todo_id}"


TOOL_FUNCTIONS = {
    "add_todo": add_todo,
    "edit_todo": edit_todo,
    "mark_completed": mark_completed,
    "list_todos": list_todos,
    "remove_todo": remove_todo,
}
