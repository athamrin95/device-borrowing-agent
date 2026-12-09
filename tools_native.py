from datetime import datetime, timedelta
import json
from aturan import DB_PATH, cari_perangkat, periksa_argumen_pinjam
from penyimpanan import get_records, insert_record


TOOLS = [
    {
        "type": "function",
        "name": "find_existing_devices",
        "description": (
            "Find existing device(s) from the database given the word/text argument that is used to find and match said device(s)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The word/text that is used to find the device(s) from the database.",
                },
            },
            "required": ["text"],
        },
    },
    {
        "type": "function",
        "name": "find_borrowed_devices",
        "description": (
            "Find all the devices that are being borrowed from the database given the date."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "date_string": {
                    "type": "string",
                    "description": "The date_string argument, which must be given in YYYY-MM-DD format.",
                },
            },
            "required": ["date_string"],
        },
    },
    {
        "type": "function",
        "name": "borrow_a_device",
        "description": (
            "Begin the process of borrowing a device when user wishes to do so. The start_date argument must be given in YYYY-MM-DD format."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "device_code_name": {
                    "type": "string",
                    "description": "The device name that the user wishes to borrow.",
                },
                "borrower_name": {
                    "type": "string",
                    "description": "The borrower's name that will be associated with the borrowed item.",
                },
                "start_date": {
                    "type": "string",
                    "description": "The start_date argument, which must be given in YYYY-MM-DD format",
                },
                "borrow_duration_in_days": {
                    "type": "integer",
                    "description": "The number of days that the user wishes to borrow the device.",
                },
            },
            "required": ["device_code_name", "borrower_name", "start_date", "borrow_duration_in_days"],
        },
    },
]


def find_existing_devices(text:str) -> dict:
    """Find existing device(s) from the database given the word/text argument that is used to find and match said device(s)"""
    return cari_perangkat(text)

def find_borrowed_devices(date_string:str) -> dict:
    """Find all the devices that are being borrowed from the database given the date. The date_string argument must be in YYYY-MM-DD format"""
    try:
        datetime.strptime(date_string, "%Y-%m-%d")
    except ValueError:
        return {"error": f"The given date {date_string} must follow the format YYYY-MM-DD!"}

    found = get_records(DB_PATH, date_string)
    return {"success": f"Found the following {found}. Note that each element within the list (if not empty) is a tuple with the following format: id, device codename, borrower name, start_date, and end_date."}

def borrow_a_device(device_code_name:str, borrower_name:str, start_date:str, borrow_duration_in_days:int) -> dict:
    """Begin the process of borrowing a device when user wishes to do so. The start_date argument must be given in YYYY-MM-DD format"""
    return pinjam(device_code_name, borrower_name, start_date, borrow_duration_in_days)


def pinjam(code:str, name:str, date:str, duration:int) -> dict:
    result = periksa_argumen_pinjam(code, name, date, duration)
    if result is not None:
        return result

    start_date = datetime.strptime(date, "%Y-%m-%d").date()
    end_date = start_date + timedelta(days=duration)
    start_date_str = str(start_date)
    end_date_str = str(end_date)

    result = insert_record(DB_PATH, code, name, start_date_str, end_date_str)
    if result is None:
        return{"error": f"There is a conflicting schedule for {code} for the selected date {start_date_str} to {end_date_str}."}

    return result

def tool_confirmation_checker(tool_name:str, args:str) -> bool:
    """Return True if there is a confirmation/human approval needed"""
    try:
        args_dict = json.loads(args)
    except json.JSONDecodeError:
        return {"error": "The given argument is not JSON"}
    
    if tool_name == "find_borrowed_devices":
        arg_device = args_dict.get("device_code_name", "")
        arg_borrower = args_dict.get("borrower_name", "")
        arg_start = args_dict.get("start_date", "")
        arg_borrow = args_dict.get("borrow_duration_in_days", 0)
        result = periksa_argumen_pinjam(arg_device, arg_borrower, arg_start, arg_borrow)
        if result is None:
            return True

    return False

def tool_finder(tool_name:str, args:str):
    try:
        args_dict = json.loads(args)
    except json.JSONDecodeError:
        return {"error": "The given argument is not JSON"}

    if tool_name == "find_existing_devices":
        arg = args_dict.get("text", "")
        return find_existing_devices(arg)

    elif tool_name == "find_borrowed_devices":
        arg = args_dict.get("date_string","")
        return find_borrowed_devices(arg)

    elif tool_name == "borrow_a_device":
        arg_device = args_dict.get("device_code_name", "")
        arg_borrower = args_dict.get("borrower_name", "")
        arg_start = args_dict.get("start_date", "")
        arg_borrow = args_dict.get("borrow_duration_in_days", 0)
        return borrow_a_device(arg_device, arg_borrower, arg_start, arg_borrow)
    
    else:
        return {"error": f"Tool `{tool_name}` does not exist."}


ALL_TOOLS = [find_existing_devices, find_borrowed_devices, borrow_a_device]