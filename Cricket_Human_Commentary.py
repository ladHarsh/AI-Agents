from dotenv import load_dotenv
import os

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Initialize Groq LLM
# Using a larger model if possible for better "human-level" reasoning, 
# but keeping the Llama 3.1 family as requested.
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-70b-versatile", # Stepped up to 70B for more nuanced, human-like output
    temperature=0.8 # Slightly lower temperature for more coherent, "human" storytelling
)

# Human-Level Prompt Template
# This prompt focuses on atmosphere, technical nuance, and conversational filler
# to move away from the "generic AI excitement" style.
prompt = PromptTemplate(
    input_variables=["situation", "batsman_name", "bowler_name"],
    template="""
Write simple cricket commentary for this match. 
Use easy words that a beginner would understand. 
Keep it short and natural, like a person speaking. 
Do not over-explain or use complex technical terms.
Do not use any emojis.
Do not sound like an AI.

Situation: {situation}
Batsman: {batsman_name}
Bowler: {bowler_name}

Commentary:
"""
)

# User Input
print("-" * 30)
print("Human-Level Cricket Commentary Agent")
print("-" * 30)
situation = input("Describe the match situation: ")
batsman_name = input("Who is on strike? ")
bowler_name = input("Who is running in to bowl? ")

# Create Final Prompt
final_prompt = prompt.format(
    situation=situation,
    batsman_name=batsman_name,
    bowler_name=bowler_name
)

# Generate Response
print("\nConnecting to the commentary box...\n")
response = llm.invoke(final_prompt)

# Print Output
print("LIVE COMMENTARY:")
print("=" * 50)
print(response.content)
print("=" * 50)
