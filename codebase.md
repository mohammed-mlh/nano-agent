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
```

# todos.json

```json
[
  {
    "item": "book flights",
    "completed": false,
    "created_at": "2026-03-05T22:53:41.202393"
  },
  {
    "item": "math homework",
    "completed": true,
    "created_at": "2026-03-05T23:41:07.750427"
  }
]
```

# tools\__init__.py

```py
from .weather import get_weather, TOOL_FUNCTIONS as WEATHER_TOOL_FUNCTIONS
from .todo import add_todo, list_todos, remove_todo, mark_completed, TOOL_FUNCTIONS as TODO_TOOL_FUNCTIONS

ALL_TOOLS = [get_weather, add_todo, list_todos, mark_completed, remove_todo]

TOOL_FUNCTIONS = {**WEATHER_TOOL_FUNCTIONS, **TODO_TOOL_FUNCTIONS}


def execute_tool(tool_name: str, tool_args: dict) -> str:
    if tool_name not in TOOL_FUNCTIONS:
        return f"Error: Tool '{tool_name}' not found"

    try:
        func = TOOL_FUNCTIONS[tool_name]
        return func(**tool_args)
    except Exception as e:
        return f"Error: {e}"
```

# tools\todo.py

```py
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

