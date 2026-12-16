"""Deterministic service dispatch for accepted CLINC150 intents."""
import ast
from contextlib import closing
from datetime import datetime
import json
import math
import operator
import os
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

REGISTRY = json.loads(Path(__file__).with_name("intent_registry.json").read_text())["intents"]
DEFAULT_ZONE = "Asia/Hong_Kong"
ALIASES = {
    "hong kong":"Asia/Hong_Kong","london":"Europe/London","new york":"America/New_York",
    "tokyo":"Asia/Tokyo","paris":"Europe/Paris","los angeles":"America/Los_Angeles",
    "eastern":"America/New_York","central":"America/Chicago",
    "mountain":"America/Denver","pacific":"America/Los_Angeles",
    "utc":"UTC","gmt":"GMT",
}
OPS = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
DB = Path(os.getenv("INTENTBOT_SHOPPING_DB",str(Path(__file__).resolve().parents[1]/".intentbot-shopping.sqlite3")))


def calculator(text):
    expression = text.lower().strip().rstrip("?.! ")
    expression = re.sub(r"^(?:please )?(?:calculate|compute|evaluate|what (?:is|does)|how much is)\s+", "", expression)
    expression = re.sub(r"\s+(?:equal|equals|for me|please)$","",expression)
    words = {"plus":"+","minus":"-","times":"*","multiplied by":"*","divided by":"/","x":"*"}
    for word,symbol in words.items():
        expression=re.sub(rf"\b{word}\b",symbol,expression)
    expression=expression.replace("×","*").replace("÷","/").strip()
    if not expression or len(expression)>100 or not re.fullmatch(r"[0-9+*/().\s-]+",expression):
        raise ValueError("Enter a basic arithmetic expression, such as 7 × (3 + 2).")

    def evaluate(node,depth=0):
        if depth>20:
            raise ValueError("The expression is too deeply nested.")
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            value=node.value
        elif isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
            value=evaluate(node.operand,depth+1)
            if isinstance(node.op,ast.USub):
                value=-value
        elif isinstance(node,ast.BinOp) and type(node.op) in OPS:
            value=OPS[type(node.op)](evaluate(node.left,depth+1),evaluate(node.right,depth+1))
        else:
            raise ValueError("Use only addition, subtraction, multiplication, division and parentheses.")
        if abs(value)>1e15 or not math.isfinite(value):
            raise ValueError("Use numbers and results within ±10¹⁵.")
        return value

    try:
        result=evaluate(ast.parse(expression,mode="eval").body)
    except ZeroDivisionError:
        raise ValueError("Division by zero is undefined.") from None
    except SyntaxError:
        raise ValueError("That expression is incomplete or invalid.") from None
    return f"{result:.12g}", {"Expression":expression,"Result":f"{result:.12g}"}


def current_time(text):
    normalized = text.lower().strip().rstrip("?.! ")
    explicit = re.search(r"(?<!\w)(?:[a-z_]+/)+[a-z_+\-0-9]+",normalized)
    if explicit:
        zones={zone.lower():zone for zone in available_timezones()}
        zone=zones.get(explicit.group())
    else:
        location=re.search(r"\b(?:in|for|at)\s+(.+)$",normalized)
        utc=re.search(r"\b(?:utc|gmt)\b(?:\s*[+-]\s*\d+(?::\d+)?)?",normalized)
        if location:
            name=re.sub(r"\s+(?:right now|now|time zone|timezone|time)$","",location[1].removeprefix("the ")).strip()
            zone=ALIASES.get(name)
        elif utc:
            zone=ALIASES.get(utc.group())
        elif re.fullmatch(r"(?:(?:please\s+)?(?:tell me\s+)?(?:the\s+)?(?:what(?:'s| is)\s+(?:the\s+)?)?(?:current\s+time|time(?:\s+is it)?)(?:\s+(?:right now|now|please))?)",normalized):
            zone=DEFAULT_ZONE
        else:
            zone=None
    try:
        if zone is None:
            raise ZoneInfoNotFoundError
        now=datetime.now(ZoneInfo(zone))
    except ZoneInfoNotFoundError:
        raise ValueError("Specify a supported time zone such as Asia/Hong_Kong, Europe/London or UTC.") from None
    return now.strftime("%H:%M:%S"),{"Time":now.strftime("%H:%M:%S"),"Date":now.date().isoformat(),"Time zone":zone}


def shopping(intent,text,session_id):
    if not session_id:
        raise ValueError("Open a chat session to use its shopping list.")
    action,item=None,None
    if intent=="shopping_list_update":
        request=text.strip().rstrip(".!? ")
        operation=re.fullmatch(r"(?:please\s+)?(add|put|remove|delete|cross out|take off)\s+(.+?)\s+(to|on|from|off)\s+(?:my |the )?shopping list(?:,? please)?",request,re.I)
        if not operation:
            raise ValueError("Use one explicit action, such as “Add milk to my shopping list” or “Remove milk from my shopping list”.")
        verb,item,preposition=operation.groups()
        action="add" if verb.lower() in {"add","put"} else "remove"
        if (preposition.lower() in {"to","on"}) != (action=="add") or not re.fullmatch(r"[\w][\w '\-]{0,79}",item) or re.search(r"\b(and|or|then|all|everything|instead|except|remove|delete|add)\b",item,re.I):
            raise ValueError("Name one specific item and specify whether to add or remove it.")
    with closing(sqlite3.connect(DB, timeout=3)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS shopping (session TEXT, item_key TEXT, item TEXT, PRIMARY KEY(session, item_key))")
        if action=="add":
            changed=connection.execute("INSERT OR IGNORE INTO shopping VALUES (?, ?, ?)",(session_id,item.casefold(),item)).rowcount
            reply=f"Added {item} to this shopping list." if changed else f"{item} is already on this shopping list."
        elif action=="remove":
            changed=connection.execute("DELETE FROM shopping WHERE session=? AND item_key=?",(session_id,item.casefold())).rowcount
            reply=f"Removed {item} from this shopping list." if changed else f"{item} was not on this shopping list."
        else:
            reply="Here is this conversation’s shopping list."
        items=[row[0] for row in connection.execute("SELECT item FROM shopping WHERE session=? ORDER BY rowid",(session_id,))]
    return reply,{"Items":items}


def dispatch(intent,text,session_id):
    entry=REGISTRY[intent]
    kind=entry["response_type"]
    result=dict(response_type=kind,service_name=entry["service_name"])
    if kind=="llm":
        return result
    result["service_card"]={k:entry[k] for k in ("display_name","domain","description","required_parameters","icon","color")}
    if kind=="service_card":
        return dict(result,response_source=kind,reply=f'{entry["service_name"]} is not connected.',
                    service_status="Not Connected")
    started=perf_counter()
    try:
        if intent=="calculator":
            reply,data=calculator(text)
        elif intent=="time":
            reply,data=current_time(text)
        else:
            reply,data=shopping(intent,text,session_id)
        status="Completed"
    except ValueError as error:
        reply,data,status=str(error),{}, "Needs input"
    except sqlite3.Error:
        reply,data,status="The shopping list could not be accessed.",{}, "Unavailable"
    return dict(result,reply=reply,tool_result=data,service_status=status,
                response_source=kind,tool_ms=(perf_counter()-started)*1000)
