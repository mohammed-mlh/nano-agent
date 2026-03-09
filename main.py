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
