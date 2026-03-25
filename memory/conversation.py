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