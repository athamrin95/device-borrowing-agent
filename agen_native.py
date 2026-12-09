import os
import json
from datetime import datetime
import threading
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI
from tools_native import TOOLS, tool_confirmation_checker, tool_finder


MAX_MESSAGE_ROUND = 3 # How many previous rounds of user queries -> agent response you want to keep.
RECURSION_LIMIT = 10 # Amount of time agent can keep invoking tool calls repeatedly
INSTRUCTIONS = f"""
    Today's date is {datetime.now().date()}
    Give your answer in Bahasa Indonesia.
    Only use the tool to find devices potentially stored in the database, not for every one of the user's query.
    Present your findings from the tools as-is, do not invent non-existent results.
    If nothing is found from using the tools, then simply inform the user that whatever they are requesting for is not found.
    You are only allowed to request one tool per function call (no multiple tools all at once). If multiple tools are needed, then call them one after another. 
    """
ALL_MESSAGES = {} # Store {"session_id" : [message_list], ...}
MODEL = None
MESSAGES_LOCK = threading.Lock()


def check_env(api_key:str, base_url:str, model:str) -> str | None:
    """Returns None if .env is loaded properly and the necessary properties are present."""
    if any(value is None or value == "" for value in(api_key, base_url, model)):
        return "OPENROUTER_API_KEY, OPENROUTER_BASE_URL, and/or OPENROUTER_MODEL is missing or cannot be read from your .env file. Exiting..."
    else:
        return None

def create_agent_native_openai_openrouter() -> Any:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL")
    model_name = os.getenv("OPENROUTER_MODEL")

    env_error = check_env(api_key, base_url, model_name)
    if env_error:
        raise RuntimeError(env_error)

    global MODEL; MODEL = model_name
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    return client

def get_field(item, key, default=None):
  if isinstance(item, dict):
    return item.get(key, default)
  return getattr(item, key, default)

def trim_messages(message_list: list) -> list:
    """Keep only the last few rounds of messages as stated in MAX_MESSAGE_ROUND to fit context window."""
    humanmessage_index_list = [
        i for i, msg in enumerate(message_list) if get_field(msg, "role") == "user"
    ]

    if len(humanmessage_index_list) <= MAX_MESSAGE_ROUND:
        # No trimming needed
        return message_list

    # Cut-off the excess messages
    new_message_list = message_list[humanmessage_index_list[-MAX_MESSAGE_ROUND]:]
    return new_message_list

def get_session_messages(session_id: str) -> list:
  with MESSAGES_LOCK:
    return list(ALL_MESSAGES.get(session_id, []))

def set_session_messages(session_id: str, messages: list) -> None:
  with MESSAGES_LOCK:
    ALL_MESSAGES[session_id] = list(messages)

def run_chat(agent: Any, session_id: str, query: str) -> dict:
    this_messages = get_session_messages(session_id)

    if this_messages:
        # Check if the last message is a function_call (we assume that the operation was previously interrupted)
        # To make things simpler for now, we are only expecting one tool per function call
        if get_field(this_messages[-1], "type") == "function_call":
            return {
                "answer": None,
                "confirmation": {
                    "interrupt_id": get_field(this_messages[-1], "call_id"),
                    "tool_name": get_field(this_messages[-1], "name"),
                },
            }
    this_messages = trim_messages(this_messages)
    this_messages.append({"role": "user", "content": query})
    try:
        max_chains = RECURSION_LIMIT
        chain_number = 0
        while chain_number < max_chains:
            chain_number += 1
            response = agent.responses.create(
                model=MODEL,
                instructions=INSTRUCTIONS,
                input=this_messages,
                tools=TOOLS,
            )
            this_messages += response.output

            tools_called = False
            for item in response.output:
                # To make things simpler for now, we are only expecting one tool per function call
                if item.type == "function_call":
                    # Check for any functions that require human approval/interrupt
                    if tool_confirmation_checker(item.name, item.arguments):
                        # Human approval required, appending messages and returning the details to the user
                        set_session_messages(session_id, this_messages)
                        return {
                            "answer": response.output_text if response.output_text != "" else None,
                            "confirmation": {
                                "interrupt_id": item.call_id,
                                "tool_name": item.name,
                            },
                        }
                    # No human approval needed, preparing the answer/response for received function call
                    tools_called = True
                    tool_output = json.dumps(tool_finder(item.name, item.arguments))
                    this_messages.append(
                        {
                            "type": "function_call_output",
                            "call_id": item.call_id,
                            "output": tool_output,
                        }
                    )   
            if not tools_called:
                # This should be the "final" answer from the agent to the user's query
                set_session_messages(session_id, this_messages)
                return {
                    "answer": response.output_text if response.output_text != "" else None,
                    "confirmation": None,
                }
            
        # Over the recursion limit
        return {
            "answer": "Sorry but your query is too complex for us to process all at once. Please simplify the query.",
            "confirmation": None,
        }

    except Exception as e:
        print(e)
        # e should be logged somewhere and not displayed back
        return {"error": "Exception error caught!"}

def run_confirmation(agent: Any, session_id: str, interrupt_id: str | None, approved: bool,) -> dict:
    if interrupt_id is None or not interrupt_id:
        return {"error": "Empty interrupt_id!"}
    
    this_messages = get_session_messages(session_id)

    if not this_messages:
        return None

    found_interrupt = False
    # Check if the last message is a function_call (we assume that the operation was previously interrupted)
    # To make things simpler for now, we are only expecting one tool per function call
    if get_field(this_messages[-1], "type") == "function_call":
        if get_field(this_messages[-1], "call_id") == interrupt_id:
            found_interrupt = True
    if not found_interrupt:
        return None

    if approved:
        tool_output = json.dumps(tool_finder(get_field(this_messages[-1], "name"), get_field(this_messages[-1], "arguments")))
        this_messages.append(
            {
                "type": "function_call_output",
                "call_id": interrupt_id,
                "output": tool_output,
            }
        )   
    else:
        this_messages.append(
            {
                "type": "function_call_output",
                "call_id": interrupt_id,
                "output": "User has manually rejected this tool confirmation process.",
            }
        )   
    try:    
        max_chains = RECURSION_LIMIT
        chain_number = 0
        while chain_number < max_chains:
            chain_number += 1
            response = agent.responses.create(
                model=MODEL,
                instructions=INSTRUCTIONS,
                input=this_messages,
                tools=TOOLS,
            )
            this_messages += response.output

            tools_called = False
            for item in response.output:
                # To make things simpler for now, we are only expecting one tool per function call
                if item.type == "function_call":
                    # Check for any functions that require human approval/interrupt
                    if tool_confirmation_checker(item.name, item.arguments):
                        # Human approval required, appending messages and returning the details to the user
                        set_session_messages(session_id, this_messages)
                        return {
                            "answer": response.output_text if response.output_text != "" else None,
                            "confirmation": {
                                "interrupt_id": item.call_id,
                                "tool_name": item.name,
                            },
                        }
                    # No human approval needed, preparing the answer/response for received function call
                    tools_called = True
                    tool_output = json.dumps(tool_finder(item.name, item.arguments))
                    this_messages.append(
                        {
                            "type": "function_call_output",
                            "call_id": item.call_id,
                            "output": tool_output,
                        }
                    )   
            if not tools_called:
                # This should be the "final" answer from the agent to the user's query
                set_session_messages(session_id, this_messages)
                return {
                    "answer": response.output_text if response.output_text != "" else None,
                    "confirmation": None,
                }
            
        # Over the recursion limit
        return {
            "answer": "Sorry but the confirmation process is too complex for us to run all at once.",
            "confirmation": None,
        }

    except Exception as e:
        # e should be logged somewhere and not displayed back
        return {"error": "Exception error caught!"}