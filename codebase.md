# .gitignore

```
.venv/
__pycache__/
*.pyc
*.pyo
*.pyd
*.pyw
*.pyz
*.pywz
*.pyzw
*.pyzwz
*.pyzwzw
*.pyzwzwz
.mypy_cache/
.pytest_cache/
.ruff_cache/
.vscode/
.DS_Store
.env
.env.local
.env.development.local
.env.test.local
.env.production.local
.env.development
.env.test

articles/*.txt
```

# config.py

```py
"""
Configuration for Gemini assistant
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Gemini Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GOOGLE_CALENDAR_API_KEY = os.getenv("GOOGLE_CALENDAR_API_KEY")
GOOGLE_CALENDAR_ID = os.getenv("GOOGLE_CALENDAR_ID")
DEFAULT_MODEL = "gemini-2.5-flash"

# App Settings
MAX_HISTORY = 10
TODO_FILE = "todo_list.json"

# Validate
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

```

# llm\__init__.py

```py

```

# llm\client.py

```py
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class GeminiClient:
    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")

        self.client = genai.Client(api_key=api_key)
        self.model_name = "gemini-2.5-flash"

        self.generation_config = types.GenerateContentConfig(
            temperature=0.7,
            top_p=0.95,
            top_k=40,
            max_output_tokens=2048,
        )

    def convert_messages_to_contents(self, messages: List[Dict[str, Any]]) -> List[types.Content]:
        """
        Convert OpenAI-style messages into Gemini Content objects.
        """
        contents: List[types.Content] = []

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")

            if role == "system":
                # handled separately as system_instruction
                continue

            if role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=str(content))],
                    )
                )

            elif role == "assistant":
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=str(content))],
                    )
                )

            elif role == "tool":
                # Basic fallback representation.
                # Proper tool round-tripping should use Part.from_function_response(...)
                contents.append(
                    types.Content(
                        role="tool",
                        parts=[types.Part.from_text(text=f"[Tool Result]: {content}")],
                    )
                )

        return contents

    def get_response(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Any]] = None,
    ):
        """
        Single request using full conversation history.
        This is the cleanest way when you already have the whole message list.
        """
        try:
            system_content: Optional[str] = None
            for msg in messages:
                if msg.get("role") == "system":
                    system_content = msg.get("content", "")

            contents = self.convert_messages_to_contents(messages)

            config_kwargs: Dict[str, Any] = {
                "temperature": self.generation_config.temperature,
                "top_p": self.generation_config.top_p,
                "top_k": self.generation_config.top_k,
                "max_output_tokens": self.generation_config.max_output_tokens,
            }

            if system_content:
                config_kwargs["system_instruction"] = system_content

            if tools:
                config_kwargs["tools"] = tools

            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            return response

        except Exception as e:
            print(f"Gemini Error: {e}")
            return None

    def get_chat_response(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Any]] = None,
    ):
        """
        Alternative chat-style usage.
        Only really useful if you want to keep using the same chat object across turns.
        """
        try:
            system_content: Optional[str] = None
            non_system_messages: List[Dict[str, Any]] = []

            for msg in messages:
                if msg.get("role") == "system":
                    system_content = msg.get("content", "")
                else:
                    non_system_messages.append(msg)

            if not non_system_messages:
                raise ValueError("No non-system messages provided")

            contents = self.convert_messages_to_contents(non_system_messages)

            config_kwargs: Dict[str, Any] = {
                "temperature": self.generation_config.temperature,
                "top_p": self.generation_config.top_p,
                "top_k": self.generation_config.top_k,
                "max_output_tokens": self.generation_config.max_output_tokens,
            }

            if system_content:
                config_kwargs["system_instruction"] = system_content

            if tools:
                config_kwargs["tools"] = tools

            history = contents[:-1]
            last_message = contents[-1]

            chat = self.client.chats.create(
                model=self.model_name,
                history=history,
                config=types.GenerateContentConfig(**config_kwargs),
            )

            # send_message usually wants the current turn content/text
            response = chat.send_message(last_message.parts[0].text or "")
            return response

        except Exception as e:
            print(f"Gemini Chat Error: {e}")
            return None

    def extract_function_calls(self, response) -> List[tuple[str, Dict[str, Any]]]:
        """
        Extract function calls from Gemini response.
        Works with the current SDK's response.function_calls helper.
        """
        function_calls: List[tuple[str, Dict[str, Any]]] = []

        if not response:
            return function_calls

        # Preferred current SDK way
        calls = getattr(response, "function_calls", None)
        if calls:
            for call in calls:
                name = getattr(call, "name", None)
                args = getattr(call, "args", {}) or {}
                if name:
                    function_calls.append((name, dict(args)))
            return function_calls

        # Fallback manual parsing
        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                function_call = getattr(part, "function_call", None)
                if function_call:
                    name = getattr(function_call, "name", None)
                    args = getattr(function_call, "args", {}) or {}
                    if name:
                        function_calls.append((name, dict(args)))

        return function_calls

    def extract_text(self, response) -> Optional[str]:
        """
        Extract text from Gemini response.
        """
        if not response:
            return None

        text = getattr(response, "text", None)
        if text:
            return text

        text_parts: List[str] = []
        candidates = getattr(response, "candidates", None) or []

        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if part_text:
                    text_parts.append(part_text)

        return "\n".join(text_parts) if text_parts else None

    def close(self) -> None:
        self.client.close()
```

# main.py

```py
#!/usr/bin/env python3
"""
Personal Assistant with Gemini - Tool Use Example
"""

from rich.console import Console
from rich.panel import Panel
from llm.client import GeminiClient
from memory.conversation import ConversationMemory
from tools import ALL_TOOLS, execute_tool

console = Console()
llm = GeminiClient()
memory = ConversationMemory(max_messages=10)

# System prompt (SAME as before)
SYSTEM_PROMPT = """You are a helpful personal assistant. You have access to tools that can:
- Get weather information
- Manage a todo list
- Read Google Calendar events from the configured calendar

When you need to use a tool, respond with a function call.
When you don't need tools, respond normally in natural language.

Be friendly, concise, and helpful."""

def process_function_calls(response):
    """Process any function calls in the Gemini response"""
    function_calls = llm.extract_function_calls(response)
    
    if not function_calls:
        return False
    
    for func_name, func_args in function_calls:
        console.print(f"[yellow]🛠️  Using tool: {func_name}[/yellow]")
        console.print(f"[dim]Args: {func_args}[/dim]")
        
        # Execute the tool
        result = execute_tool(func_name, func_args)
        
        # Add tool result to memory
        memory.add_tool_message(result)
        
        console.print(f"[dim]Result: {result[:100]}...[/dim]")
    
    return True

def main_loop():
    """Main interaction loop"""
    console.print(Panel.fit(
        "🤖 Personal Assistant with Gemini",
        title="Welcome",
        border_style="green"
    ))
    
    # Initialize conversation with system prompt
    memory.messages.append({"role": "system", "content": SYSTEM_PROMPT})
    
    while True:
        # Get user input
        user_input = console.input("\n[bold blue]You:[/bold blue] ")
        
        if user_input.lower() in ['exit', 'quit', 'bye']:
            console.print("[green]Goodbye![/green]")
            break
        
        # Add user message to memory
        memory.add_user_message(user_input)
        
        # Get Gemini response (may include function calls)
        response = llm.get_response(memory.get_messages(), tools=ALL_TOOLS)
        
        if not response:
            console.print("[red]Error getting response from Gemini[/red]")
            continue
        
        # Check for function calls
        has_function_calls = process_function_calls(response)
        
        if has_function_calls:
            # After tools are executed, get final response
            final_response = llm.get_response(memory.get_messages())
            if final_response:
                text = llm.extract_text(final_response)
                if text:
                    console.print(f"\n[bold green]Assistant:[/bold green] {text}")
                    memory.add_assistant_message(text)
        else:
            # No function calls, just respond with text
            text = llm.extract_text(response)
            if text:
                console.print(f"\n[bold green]Assistant:[/bold green] {text}")
                memory.add_assistant_message(text)

if __name__ == "__main__":
    try:
        main_loop()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. Goodbye![/yellow]")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")

```

# memory\__init__.py

```py

```

# memory\conversation.py

```py
"""
Simple conversation memory - stores recent messages
IDENTICAL to OpenAI version
"""


# Base schema of messages:
# {"role": "user", "content": "What's the weather in Rabat?"}                                                                          

class ConversationMemory:
    def __init__(self, max_messages=10):
        self.messages = []
        self.max_messages = max_messages
    
    def add_user_message(self, content):
        self.messages.append({"role": "user", "content": content})
        self._trim()
    
    def add_assistant_message(self, content):
        self.messages.append({"role": "assistant", "content": content})
        self._trim()
    
    def add_tool_message(self, content, tool_call_id=None):
        # Gemini doesn't use tool_call_id, but we'll keep the parameter for compatibility
        self.messages.append({"role": "tool", "content": content})
        self._trim()
    
    def get_messages(self):
        return self.messages
    
    def _trim(self):
        if len(self.messages) > self.max_messages:
            # Keep system message if present, remove oldest others
            if self.messages and self.messages[0]["role"] == "system":
                self.messages = [self.messages[0]] + self.messages[-self.max_messages+1:]
            else:
                self.messages = self.messages[-self.max_messages:]
    
    def clear(self):
        self.messages = []
```

# requirements.txt

```txt
google-genai
python-dotenv
requests
typer
rich
beautifulsoup4

```

# todos.json

```json
[
  {
    "id": 210,
    "todo": "Complete 1st Chapter of Fiqh Ibadata",
    "project": "",
    "completed": false,
    "priority": "medium",
    "note": "",
    "date": "2026-03-09T13:49:32.995058",
    "created_at": "2026-03-09T13:49:32.995058"
  },
  {
    "id": 336,
    "todo": "Fix the last two bugs on BHL",
    "project": "",
    "completed": true,
    "priority": "medium",
    "note": "",
    "date": "2026-03-09T13:49:33.432039",
    "created_at": "2026-03-09T13:49:33.432039"
  },
  {
    "id": 755,
    "todo": "Generate voiceover and scenes for PD video #2",
    "project": "",
    "completed": true,
    "priority": "medium",
    "note": "",
    "date": "2026-03-09T13:49:33.913555",
    "created_at": "2026-03-09T13:49:33.913555"
  },
  {
    "id": 670,
    "todo": "Create a plan for OBS project",
    "project": "",
    "completed": false,
    "priority": "high",
    "note": "",
    "date": "2026-03-09T13:54:17.245667",
    "created_at": "2026-03-09T13:54:17.245667"
  },
  {
    "id": 341,
    "todo": "Implement cloud-based storage for my data of Jarvis",
    "project": "",
    "completed": false,
    "priority": "medium",
    "note": "",
    "date": "2026-03-09T13:54:17.763775",
    "created_at": "2026-03-09T13:54:17.763775"
  },
  {
    "id": 235,
    "todo": "Improve the schema of todos of jarvis: add project, tags, date, id",
    "project": "",
    "completed": true,
    "priority": "medium",
    "note": "",
    "date": "2026-03-09T13:54:18.492734",
    "created_at": "2026-03-09T13:54:18.492734"
  },
  {
    "id": 616,
    "todo": "Complete the website of GravixAgency",
    "project": "Gravix",
    "completed": false,
    "priority": "medium",
    "note": "",
    "date": "2026-03-10T06:22:32.237737",
    "created_at": "2026-03-10T06:22:32.237737"
  },
  {
    "id": 234,
    "todo": "Write the copy of the site",
    "project": "Gravix",
    "completed": false,
    "priority": "medium",
    "note": "",
    "date": "2026-03-10T06:22:32.256257",
    "created_at": "2026-03-10T06:22:32.256257"
  },
  {
    "id": 722,
    "todo": "Deploy the site to Netlify",
    "project": "Gravix",
    "completed": false,
    "priority": "medium",
    "note": "",
    "date": "2026-03-10T06:22:32.268129",
    "created_at": "2026-03-10T06:22:32.268129"
  },
  {
    "id": 213,
    "todo": "Add real email contact form",
    "project": "Gravix",
    "completed": false,
    "priority": "medium",
    "note": "",
    "date": "2026-03-10T06:22:32.280713",
    "created_at": "2026-03-10T06:22:32.280713"
  },
  {
    "id": 922,
    "todo": "Do homework",
    "project": "",
    "completed": false,
    "priority": "medium",
    "note": "",
    "date": "2026-03-10T11:46:24.086849",
    "created_at": "2026-03-10T11:46:24.086849"
  }
]
```

# tools\__init__.py

```py
from .weather import get_weather, TOOL_FUNCTIONS as WEATHER_TOOL_FUNCTIONS
from .todo import (
    add_todo,
    edit_todo,
    list_todos,
    remove_todo,
    mark_completed,
    TOOL_FUNCTIONS as TODO_TOOL_FUNCTIONS,
)
from .calendar import list_calendar_events, TOOL_FUNCTIONS as CALENDAR_TOOL_FUNCTIONS

ALL_TOOLS = [get_weather, add_todo, edit_todo, list_todos, mark_completed, remove_todo, list_calendar_events]

TOOL_FUNCTIONS = {**WEATHER_TOOL_FUNCTIONS, **TODO_TOOL_FUNCTIONS, **CALENDAR_TOOL_FUNCTIONS}


def execute_tool(tool_name: str, tool_args: dict) -> str:
    if tool_name not in TOOL_FUNCTIONS:
        return f"Error: Tool '{tool_name}' not found"

    try:
        func = TOOL_FUNCTIONS[tool_name]
        return func(**tool_args)
    except Exception as e:
        return f"Error: {e}"

```

# tools\calendar.py

```py
from datetime import datetime, timezone
from urllib.parse import quote

import requests

from config import GOOGLE_CALENDAR_API_KEY, GOOGLE_CALENDAR_ID

BASE_URL = "https://www.googleapis.com/calendar/v3"


def list_calendar_events(
    max_results: int = 10,
    time_min: str | None = None,
) -> str:
    calendar_id = (GOOGLE_CALENDAR_ID or "").strip()
    if not calendar_id:
        return "Error: GOOGLE_CALENDAR_ID is not configured"

    if not GOOGLE_CALENDAR_API_KEY:
        return "Error: GOOGLE_CALENDAR_API_KEY is not configured"

    if max_results < 1:
        max_results = 1
    if max_results > 50:
        max_results = 50

    if not time_min:
        time_min = datetime.now(timezone.utc).isoformat()

    try:
        encoded_calendar_id = quote(calendar_id, safe="")
        response = requests.get(
            f"{BASE_URL}/calendars/{encoded_calendar_id}/events",
            params={
                "key": GOOGLE_CALENDAR_API_KEY,
                "singleEvents": "true",
                "orderBy": "startTime",
                "timeMin": time_min,
                "maxResults": max_results,
            },
            timeout=10,
        )
    except requests.exceptions.RequestException as e:
        return f"Error: {e}"

    if response.status_code != 200:
        return f"Error: calendar service returned status {response.status_code} - {response.text}"

    data = response.json()
    items = data.get("items", [])
    if not items:
        return f"No upcoming events found for calendar '{calendar_id}'."

    lines = []
    for i, event in enumerate(items, start=1):
        summary = str(event.get("summary") or "Untitled event")
        start_data = event.get("start", {})
        start_value = start_data.get("dateTime") or start_data.get("date") or "Unknown start"
        lines.append(f"{i}. {summary} ({start_value})")

    return "\n".join(lines)


TOOL_FUNCTIONS = {
    "list_calendar_events": list_calendar_events,
}

```

# tools\todo.py

```py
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

```

# tools\weather.py

```py
from urllib.parse import quote

import requests


def get_weather(city: str) -> str:
    city = (city or "").strip()
    if not city:
        return "Error: 'city' cannot be empty"

    try:
        encoded_city = quote(city)
        response = requests.get(
            f"https://wttr.in/{encoded_city}?format=%t+%c+%w",
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        )

        print("...")

        if response.status_code != 200:
            return f"Error: weather service returned status {response.status_code}"

        weather = response.text.strip()
        if not weather:
            return f"Error: empty weather response for '{city}'"

        print("weatehr")

        return f"The act-weather in {city} is {weather}"
    except requests.exceptions.RequestException as e:
        return f"Error: {e}"


TOOL_FUNCTIONS = {
    "get_weather": get_weather,
}
```

