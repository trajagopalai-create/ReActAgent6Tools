from langchain_core.tools import tool
from datetime import datetime
##  Calculator 
@tool
def calculator(expression: str) -> str:
    '''Calculate any math expression like 25*48 or 100/4+50.'''
    try:
        return f'Result: {eval(expression)}'
    except:
        return 'Invalid expression!'

## Weather
@tool
def get_weather(city: str) -> str:
    '''Get current weather for any Indian city.'''
    data = {
        'coimbatore': '28C, Sunny, Humidity: 65%',
        'bangalore': '24C, Cloudy, Humidity: 70%',
        'chennai': '32C, Hot, Humidity: 80%',
        'madurai': '30C, Partly Cloudy, Humidity: 72%',
    }
    return data.get(city.lower(), f'Not avilable for {city}')

## Search Documents

@tool
def search_documents(query: str) -> str:
    ''' Search company documents for HR policies and company info. '''
    results = vectorstore.similarity_search(query, k=2)
    if results:
        return '\n'.join([doc.page_content for doc in results])
    return 'No relevant info found. '

## Email
@tool
def send_email(to: str, subject: str, body: str) -> str:
    '''Send an automated email notification.'''
    return f'Email sent to {to} with subject: {subject}'

## Workato Automation
@tool
def trigger_workato_recipo(recipe_name: str) -> str:
    '''Trigger a Workato automation recipe by name.'''
    recipes = {
        'invoice':  'Invoice processing triggered!',
        'onboarding': 'Employee onboarding triggered!',
    }
    return recipes.get(recipe_name.lower(), f'Recipe not found: {recipe_name}')

## DateTime
@tool
def get_date_time() -> str:
    ''' Get current date and time.'''
    now = datetime.now()
    return (f'Date: {now.strftime("%A, %B, %d, %Y")}'
            f'Time: {now.strftime("%I:%M %p")}')


## Create and RunAgent
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import time

tools = [calculator, get_weather, search_documents,
         send_email, trigger_workato_recipo, get_date_time]

from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0
)
agent = create_agent(
    model=llm,
    tools=tools
)

def run_agent(question):
    response = agent.invoke({'messages': [HumanMessage(content=question)]})
    for msg in response['messages']:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                print(f' Tool: {tc["name"]} -> {tc["args"]}')
        elif isinstance(msg, ToolMessage):
            print(f' Result: {msg.content[:100]}')
    final = response['messages'][-1].content
    if final:
        print(f'Answer: {final}')
    time.sleep(8)  # rate limit

if __name__ == "__main__":
    print("ReAct Agent with 6 Tools")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        run_agent(question)


