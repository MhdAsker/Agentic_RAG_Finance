from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

@tool
def calculator(expression: str) -> str:
    """Useful for evaluating math expressions. Input should be a valid mathematical expression (e.g., '44.1 - 43.3' or '169.15 / 383.29')."""
    try:
        # Evaluate simple math expressions safely
        # Note: In a production environment, use a safer eval like `numexpr` or an AST parser.
        allowed_names = {"__builtins__": None}
        result = eval(expression, allowed_names, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

# DuckDuckGo Tool
web_search_tool = DuckDuckGoSearchRun(
    name="web_search", 
    description="A wrapper around DuckDuckGo Search. Useful for when you need to answer questions about current events, realtime information, or news sentiment."
)

@tool
def calculate_pe_ratio(price: float, eps: float) -> str:
    """Calculates the Price-to-Earnings (P/E) ratio given the current stock price and Earnings Per Share (EPS)."""
    try:
        pe = price / eps
        return f"The calculated P/E ratio is {pe:.2f}"
    except ZeroDivisionError:
        return "Error: Earnings Per Share (EPS) cannot be zero."
    except Exception as e:
        return f"Error executing calculation: {str(e)}"

@tool
def calculate_profit_margin(net_income: float, revenue: float) -> str:
    """Calculates the Net Profit Margin as a percentage given net income and total revenue."""
    try:
        margin = (net_income / revenue) * 100
        return f"The calculated Net Profit Margin is {margin:.2f}%"
    except ZeroDivisionError:
        return "Error: Revenue cannot be zero."
    except Exception as e:
        return f"Error executing calculation: {str(e)}"

@tool
def calculate_yoy_growth(current_val: float, past_val: float) -> str:
    """Calculates Year-over-Year (YoY) growth as a percentage given the current year value and previous year value."""
    try:
        growth = ((current_val - past_val) / past_val) * 100
        return f"The calculated YoY growth is {growth:.2f}%"
    except ZeroDivisionError:
        return "Error: Past value cannot be zero."
    except Exception as e:
        return f"Error executing calculation: {str(e)}"

def get_tools():
    return [web_search_tool, calculator, calculate_pe_ratio, calculate_profit_margin, calculate_yoy_growth]

if __name__ == "__main__":
    tools = get_tools()
    print("Tools initialized:", tools)
    print("Test Calculator:", calculator.invoke("44.1 - 43.3"))
