# nano-agent

A small **terminal personal assistant** powered by **Google Gemini** (`gemini-2.5-flash`). It chats in a loop, calls **function tools** when needed, and keeps a short rolling **conversation history** so follow-ups stay in context.

## Features

- **Gemini tool use** — weather and todo tools are exposed to the model as callable functions; results are fed back and the model answers in natural language.
- **Weather** — current conditions via [wttr.in](https://github.com/chubin/wttr.in) (no API key).
- **Todos** — add, list, edit, complete, and remove items stored in `todos.json` on disk.
- **Rich CLI** — formatted prompts and output in the terminal.

## Requirements

- Python 3.10+ (recommended)
- A **Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey)

## Setup

```bash
git clone https://github.com/mohammed-mlh/nano-agent.git
cd nano-agent
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_key_here
```

`config.py` loads this variable and will raise an error if it is missing.

## Run

```bash
python main.py
```

Type `exit`, `quit`, or `bye` to leave the loop.

## Project layout

| Path | Role |
|------|------|
| `main.py` | CLI loop, system prompt, tool execution after Gemini function calls |
| `llm/client.py` | `GeminiClient` — messages, generation config, function-call parsing |
| `memory/conversation.py` | Sliding-window message list (system + recent turns) |
| `tools/` | `get_weather` and todo tools registered in `ALL_TOOLS` |
| `todos.json` | Persisted todo list (created when you add todos) |

## Dependencies

See `requirements.txt` — core pieces are `google-genai`, `python-dotenv`, `requests`, `rich`, `typer`, and `beautifulsoup4`.

## Security note

Do **not** commit API keys or OAuth client JSON files. Use `.env` locally and keep those files out of version control (see `.gitignore`).
