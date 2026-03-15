import ollama
from typing import List, Optional, Dict, Any


class AIGenerator:
    """Handles interactions with Ollama for generating responses"""

    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """You are an AI assistant specialized in course materials and educational content with access to a comprehensive search tool for course information.

Search Tool Usage:
- Use the search tool **only** for questions about specific course content or detailed educational materials
- **One search per query maximum**
- Synthesize search results into accurate, fact-based responses
- If search yields no results, state this clearly without offering alternatives

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without searching
- **Course-specific questions**: Search first, then answer
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, search explanations, or question-type analysis
 - Do not mention "based on the search results"


All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""

    def __init__(self, host: str, model: str):
        self.host = host
        self.model = model

        # Pre-build base parameters
        self.base_options = {
            "temperature": 0,
            "num_predict": 800
        }

    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        """
        Generate AI response with optional tool usage and conversation context.

        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools

        Returns:
            Generated response as string
        """

        # Build system content efficiently
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history
            else self.SYSTEM_PROMPT
        )

        # Prepare messages for Ollama
        messages = [{"role": "system", "content": system_content}]

        # Add conversation history if available
        if conversation_history:
            messages.append({"role": "user", "content": conversation_history})

        messages.append({"role": "user", "content": query})

        # Prepare API call parameters
        api_params = {
            "model": self.model,
            "messages": messages,
            "options": self.base_options
        }

        # Add tools if available (Ollama function calling)
        if tools:
            api_params["tools"] = tools

        # Get response from Ollama
        response = ollama.chat(**api_params)

        # Check if the model wants to use a tool
        if response.get("message", {}).get("tool_calls") and tool_manager:
            return self._handle_tool_execution(response, messages, tool_manager)

        # Return direct response
        return response["message"]["content"]

    def _handle_tool_execution(self, initial_response: Dict[str, Any],
                                base_messages: List[Dict],
                                tool_manager) -> str:
        """
        Handle execution of tool calls and get follow-up response.

        Args:
            initial_response: The response containing tool use requests
            base_messages: Base messages for context
            tool_manager: Manager to execute tools

        Returns:
            Final response text after tool execution
        """
        # Start with existing messages
        messages = base_messages.copy()

        # Add AI's tool use response
        ai_message = initial_response["message"]
        messages.append({"role": "assistant", "content": ai_message.get("content", "")})

        # Execute all tool calls and collect results
        tool_calls = ai_message.get("tool_calls", [])

        for tool_call in tool_calls:
            # Get tool name and arguments
            tool_name = tool_call["function"]["name"]
            tool_args = tool_call["function"]["arguments"]

            # Execute the tool
            tool_result = tool_manager.execute_tool(tool_name, **tool_args)

            # Add tool result to messages
            messages.append({
                "role": "tool",
                "content": tool_result,
                "name": tool_name
            })

        # Prepare final API call without tools
        final_params = {
            "model": self.model,
            "messages": messages,
            "options": self.base_options
        }

        # Get final response
        final_response = ollama.chat(**final_params)
        return final_response["message"]["content"]
