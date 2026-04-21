import json
import os
import ast
import operator
from litellm import completion

from dotenv import load_dotenv
load_dotenv()


MODEL = os.getenv("MODEL", "claude-haiku-4-5-20251001")

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression. Supports +, -, *, /, ** and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. '(100 + 50) * 2'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_units",
            "description": "Convert a numeric value between common units (km/miles, kg/pounds, celsius/fahrenheit, meters/feet).",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"}
                },
                "required": ["value", "from_unit", "to_unit"]
            }
        }
    }
]


def calculate(expression: str) -> str:
    # Safe AST-based evaluator — no exec/eval on arbitrary input
    _ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            return _ops[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            return _ops[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported operation: {type(node)}")

    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval(tree.body)
        return str(round(result, 6))
    except Exception as e:
        return f"Error: {e}"


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    table = {
        ("km", "miles"): lambda x: x * 0.621371,
        ("miles", "km"): lambda x: x * 1.60934,
        ("kg", "pounds"): lambda x: x * 2.20462,
        ("pounds", "kg"): lambda x: x / 2.20462,
        ("celsius", "fahrenheit"): lambda x: x * 9 / 5 + 32,
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5 / 9,
        ("meters", "feet"): lambda x: x * 3.28084,
        ("feet", "meters"): lambda x: x / 3.28084,
    }

    key = (from_unit.lower(), to_unit.lower())
    if key not in table:
        return f"Conversion from {from_unit} to {to_unit} is not supported."

    result = round(table[key](value), 4)
    return f"{value} {from_unit} = {result} {to_unit}"


def dispatch_tool(name: str, args: dict) -> str:
    if name == "calculate":
        return calculate(args["expression"])
    if name == "convert_units":
        return convert_units(args["value"], args["from_unit"], args["to_unit"])
    return f"Unknown tool: {name}"


def run_agent(user_message: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise assistant with access to a calculator and unit converter. "
                "Always use the tools when a numeric result is needed — do not estimate."
            )
        },
        {"role": "user", "content": user_message}
    ]

    while True:
        response = completion(model=MODEL, messages=messages, tools=tools)
        reply = response.choices[0].message

        if not reply.tool_calls:
            return reply.content

        messages.append(reply)

        for call in reply.tool_calls:
            args = json.loads(call.function.arguments)
            result = dispatch_tool(call.function.name, args)
            print(f"  [tool] {call.function.name}({args})  →  {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result
            })


if __name__ == "__main__":
    questions = [
        "Koľko je 2 ** 10 mínus 24?",
        "Prešiel som 120 km. Koľko je to míľ?",
        "Ak je vonku 37 °C, koľko je to Fahrenheitov? Je to horúco?",
        "Recept vyžaduje 2,5 libry múky. Koľko kilogramov mám kúpiť?",
    ]

    for q in questions:
        print(f"\nQ: {q}")
        print(f"A: {run_agent(q)}")
