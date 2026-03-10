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
