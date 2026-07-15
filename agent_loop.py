# from pyexpat.errors import messages

from dotenv import load_dotenv
from langchain_ollama import chat_models
from langchain.tools import tool
import ollama
from langsmith import traceable
from langsmith import Client

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

MAX_ITER = 10
MODEL = "qwen3:1.7b"

client = Client()
prompt = client.pull_prompt("hwchase17/react")

tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a product in the catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                    },
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: bronze, silver, gold.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {"type": "number", "description": "The original price"},
                    "discount_tier": {
                        "type": "string",
                        "description": "The discount tier: 'bronze', 'silver', or 'gold'",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]

@traceable(name="Ollama Chat", run_type="llm")
def ollama_chat_traced(messages):
    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)

# @tool
@traceable(run_type="tool")
def get_product_price(product : str) -> float:
    """" Look up for a price """
    print(f" >> getting product (product='{product}'")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.12}
    return prices.get(product, 0)

# @tool
@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """apply discount"""
    print(f" >> executing apply product (price={price}, tier={discount_tier}")
    disc_percentage = {"bronze": 5, "silver": 10, "gold": 50}
    disc = disc_percentage.get(discount_tier, 0)
    return round(price * (1- disc/100), 2)


def run_agent(question: str):
    # tools = [get_product_price, apply_discount]
    # tools_dict = {t.name: t for t in tools}
    tools_dict = {
        "get_product_price": get_product_price,
        "apply_discount": apply_discount,
    }
    # llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    # llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    messages1 = [
        # SystemMessage(
        #     content=(
        #         "you are a helpful shopping assistant"
        #         "1. never guess"
        #         "2. always call get_product_price"
        #         "3. only call apply discount AFTER you have received the price from get_product_price"
        #         "4. If the user doesn't apply discount tier - do not assume, ask him"
        #     )
        # ),
        {"role": "system",
         "content": ")you are a helpful shopping assistant"
                  "1. never guess"
                  "2. always call get_product_price"
                  "3. only call apply discount AFTER you have received the price from get_product_price"
                  "4. If the user doesn't apply discount tier - do not assume, ask him)"
              },
        {"role": "user", "content": question},
        # HumanMessage(
        #     content=question
        # )
    ]

    for iteration in range(1, MAX_ITER + 1):
        print(f"\n -- iteration {iteration} --- ")

        # ai_message = llm_with_tools.invoke(messages1)
        #
        # tool_calls = ai_message.tool_calls
        response = ollama_chat_traced(messages=messages1)
        ai_message = response.message

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"final answer: {ai_message.content}")
            return ai_message.content

        tool_call = tool_calls[0]
        # tool_name = tool_call.get("name")
        # tool_args = tool_call.get("args", {})
        # tool_call_id = tool_call.get("id")
        tool_name = tool_call.function.name
        tool_args = tool_call.function.arguments

        print(f"[tool] {tool_name} with args:  {tool_args} --- ")

        tool_to_use = tools_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        # observation = tool_to_use.invoke(**tool_args)
        observation = tool_to_use(**tool_args)
        print(f"  [Tool Result] {observation}")

        messages1.append(ai_message)
        # messages1.append(ToolMessage(content=str(observation), tool_call_id = tool_call_id))
        messages1.append(
            {
                "role": "tool",
                "content": str(observation),
            }
        )

    print("ERROR: Max iterations reached without a final answer")
    return None



if __name__ == "__main__":
    print("Hello langchain")
    print()
    result = run_agent("what is the price of the laptop after gold discount?")
