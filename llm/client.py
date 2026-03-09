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