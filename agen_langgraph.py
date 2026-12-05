import os
import json
from datetime import datetime
from typing import Any, Literal
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from langgraph.errors import GraphRecursionError
from aturan import periksa_argumen_pinjam
from tools import ALL_TOOLS, borrow_a_device, find_borrowed_devices, find_existing_devices

MAX_MESSAGE_ROUND = 3 # How many previous rounds of user queries -> agent response you want to keep.
RECURSION_LIMIT = 10 # Amount of time agent can keep invoking tool calls repeatedly

def check_env(api_key:str, base_url:str, model:str) -> str | None:
    """Returns None if .env is loaded properly and the necessary properties are present."""
    if any(value is None or value == "" for value in(api_key, base_url, model)):
        return "OPENROUTER_API_KEY, OPENROUTER_BASE_URL, and/or OPENAI_MODEL is missing or cannot be read from your .env file. Exiting..."
    else:
        return None

def create_agent_langgraph_openai_openrouter() -> Any:
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL")
    model_name = os.getenv("OPENAI_MODEL")

    env_error = check_env(api_key, base_url, model_name)
    if env_error:
        raise RuntimeError(env_error)

    model = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        base_url=base_url,
    ).bind_tools(ALL_TOOLS)

    instructions = f"""
    Today's date is {datetime.now().date()}
    Give your answer in Bahasa Indonesia.
    Only use the tool to find devices potentially stored in the database, not for every one of the user's query.
    Present your findings from the tools as-is, do not invent non-existent results.
    If nothing is found from using the tools, then simply inform the user that whatever they are requesting for is not found.
    You are only allowed to request borrow_a_device tool once per tool call (no multiple borrow_a_device all at once) 
    """
    system_message = SystemMessage(content=instructions)
    
    class State(MessagesState):
        confirmation: bool | None = None
        validation_error: str | None = None

    def call_model(state: State):
        messages = state["messages"]
        humanmessage_index_list = [
            i for i, msg in enumerate(messages) if isinstance(msg, HumanMessage)
        ]
        if len(humanmessage_index_list) > MAX_MESSAGE_ROUND + 1:
            # Excess messages is trimmed before we send it to the AI, but we keep the original message history intact
            messages = messages[humanmessage_index_list[-MAX_MESSAGE_ROUND - 1]:]

        return {"messages": [model.invoke([system_message] + messages)]}
    
    def tools_condition(state: State) -> Literal["request_confirmation", "__end__"]:
        ai_message = state["messages"][-1]
        if hasattr(ai_message, "tool_calls") and len(ai_message.tool_calls) > 0:
            return "request_confirmation"
        return "__end__"
    
    def request_confirmation(state: State):
        tool_request_message = state["messages"][-1]
        for entry in tool_request_message.tool_calls:
            if entry["name"] == "borrow_a_device":
                arg_device_code_name = entry["args"].get("device_code_name", "")
                arg_borrower_name = entry["args"].get("borrower_name", "")
                arg_start_date = entry["args"].get("start_date", "")
                arg_borrow_duration_in_days = entry["args"].get("borrow_duration_in_days", 0)
                # Check for the initial requirements for the given argument. If everything passes, then we interrupt this graph to pause for human approval.
                result = periksa_argumen_pinjam(arg_device_code_name, arg_borrower_name, arg_start_date, arg_borrow_duration_in_days)
                if result is None:
                    # Everything passes, ask for confirmation
                    confirmation = interrupt(
                        f"Do you wish to borrow {arg_device_code_name} under the name {arg_borrower_name} "
                        f"at {arg_start_date} for {arg_borrow_duration_in_days} days?"
                    )
                    return {"confirmation": confirmation, "validation_error" : None}
                else:
                    # Argument validation error detected
                    return {"confirmation": False, "validation_error": result}
        return {"confirmation": None, "validation_error": None}
    
    def run_tools(state: State):
        tool_request_message = state["messages"][-1]
        message_list = []
        for entry in tool_request_message.tool_calls:
            result = ""
            if entry["name"] == "find_existing_devices":
                arg_text = entry["args"].get("text", "")
                result = find_existing_devices.invoke({"text": arg_text})
            elif entry["name"] == "find_borrowed_devices":
                arg_date_string = entry["args"].get("date_string", "")
                result = find_borrowed_devices.invoke({"date_string": arg_date_string})
            elif entry["name"] == "borrow_a_device":
                arg_device_code_name = entry["args"].get("device_code_name", "")
                arg_borrower_name = entry["args"].get("borrower_name", "")
                arg_start_date = entry["args"].get("start_date", "")
                arg_borrow_duration_in_days = entry["args"].get("borrow_duration_in_days", 0)
                 # Check for the previous human approval, if any
                if state["confirmation"]:
                    result = borrow_a_device.invoke({
                        "device_code_name": arg_device_code_name,
                        "borrower_name": arg_borrower_name,
                        "start_date": arg_start_date,
                        "borrow_duration_in_days": arg_borrow_duration_in_days
                    })
                else:
                    # If user did not previously confirmed, check if this is the result of manual rejection, or a previous validation error is detected
                    if state["validation_error"] is None:
                        result = {"error": "User rejected the confirmation to borrow said device."}
                    else:
                        result = state["validation_error"]
            else:
                result = {"error": "Tool name not recognized!"}
                
            if result:
                if "error" in result:
                    tool_message = ToolMessage(
                        content = json.dumps(result),
                        tool_call_id = entry["id"],
                        name = entry["name"],
                        status = "error"
                    )
                else:
                    tool_message = ToolMessage(
                        content = json.dumps(result),
                        tool_call_id = entry["id"],
                        name = entry["name"],
                        status = "success"
                    )
                message_list.append(tool_message)
        return {"messages": message_list}
                        
    builder = StateGraph(State)
    builder.add_node("call_model", call_model)
    builder.add_node("request_confirmation", request_confirmation)
    builder.add_node("run_tools", run_tools)
    builder.add_edge(START, "call_model")
    builder.add_conditional_edges("call_model", tools_condition)
    builder.add_edge("request_confirmation", "run_tools")
    builder.add_edge("run_tools", "call_model")

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)

def run_chat(agent: Any, session_id: str, query: str) -> dict:
    config: RunnableConfig = {"configurable": {"thread_id": session_id}, "recursion_limit": RECURSION_LIMIT}
    # Check if interrupt exist before doing anything else
    state = agent.get_state(config)
    if state is not None:
        interrupt_list = []
        for task in state.tasks:
            for interrupt in task.interrupts:
                interrupt_list.append(interrupt.value)
        if interrupt_list:
            return {"answer": None, "confirmation": interrupt_list}
    try:
        response = agent.invoke(
            {"messages": [HumanMessage(content=query)]},
            config=config,
            version="v2",
        )
    except GraphRecursionError:
        return {
            "answer": "Sorry but the query is too complex for us to process all at once. Please simplify your query.",
            "confirmation": None,
        }
    except Exception as e:
        print(e)
        # e should be logged somewhere and not displayed back
        return {"error": "Exception error caught!"}

    interrupt_list = []
    for interrupt in response.interrupts:
        interrupt_list.append(interrupt.value)
    return {
        "answer": response.value["messages"][-1].text if response.value["messages"][-1].text != "" else None,
        "confirmation": interrupt_list if interrupt_list else None,
    }

def run_confirmation(agent: Any, session_id: str, unused_interrupt_id: str | None, approved: bool,) -> dict:
    config: RunnableConfig = {"configurable": {"thread_id": session_id}, "recursion_limit": RECURSION_LIMIT}
    # Check if interrupt exist given the interrupt id
    state = agent.get_state(config)
    if state is None:
        return None
    found_interrupt = False
    for task in state.tasks:
        for interrupt in task.interrupts:
            found_interrupt = True
    if not found_interrupt:
        return None

    try:
        response = agent.invoke(
            Command(resume=approved),
            config=config,
            version="v2",
        )
    except GraphRecursionError:
        return {
            "answer": "Sorry but the confirmation process is too complex for us to run all at once.",
            "confirmation": None,
        }
    except Exception as e:
        print(e)
        # e should be logged somewhere and not displayed back
        return {"error": "Exception error caught!"}
    
    interrupt_list = []
    for interrupt in response.interrupts:
        interrupt_list.append(interrupt.value)
    return {
        "answer": response.value["messages"][-1].text if response.value["messages"][-1].text != "" else None,
        "confirmation": interrupt_list if interrupt_list else None,
    }