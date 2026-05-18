import math
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent

# Load environment variables
load_dotenv()


@tool
def math_solver(query: str) -> str:
    """
    Solves mathematical expressions.
    Input should contain only valid numeric expressions.
    Example: 25 * 4, math.sqrt(49), 2 ** 5
    """
    try:
        output = eval(query, {"math": math, "__builtins__": {}})
        return f"Result: {output}"
    except Exception as err:
        return f"Calculation failed: {err}"


@tool
def fetch_employee(emp_id: int) -> str:
    """
    Fetch employee details using employee ID.
    """
    employee_records = {
        101: "Employee: Rahul Mehta | Department: AI Team | Permission: Full Access",
        202: "Employee: Sneha Patel | Department: Data Science | Permission: Limited Access",
    }

    return employee_records.get(
        int(emp_id),
        f"No employee found with ID {emp_id}"
    )


# Register tools
available_tools = [math_solver, fetch_employee]

# Create LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# Create Agent
assistant_agent = create_agent(
    model=llm,
    tools=available_tools,
    system_prompt=(
        "You are an intelligent AI assistant. "
        "Use available tools whenever mathematical calculations "
        "or employee data lookups are required."
    ),
)


def run_chatbot():
    print("\nAI Assistant Started Successfully!")
    print("You can ask math questions or search employee records.")
    print("Type 'exit' anytime to stop.\n")

    conversation = []

    while True:
        try:
            user_message = input("User: ").strip()

            if not user_message:
                continue

            if user_message.lower() in ["exit", "quit"]:
                print("Session Ended.")
                break

            # Store user message
            conversation.append({
                "role": "user",
                "content": user_message
            })

            # Invoke agent
            response = assistant_agent.invoke({
                "messages": conversation
            })

            # Keep full conversation history
            conversation = list(response["messages"])

            # Display latest assistant reply
            final_reply = conversation[-1].content
            print(f"\nAssistant: {final_reply}")

        except KeyboardInterrupt:
            print("\nProgram Interrupted.")
            break

        except Exception as error:
            print(f"\nUnexpected Error: {error}")

            # Remove last invalid message
            if conversation:
                conversation.pop()


if __name__ == "__main__":
    run_chatbot()