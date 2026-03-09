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
