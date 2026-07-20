#imports for LLM
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI

#imports for prompt template and parser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

#imports for our agent
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor

#imports for out tools
from tools import save_tool

#define a class that specifies the exact content our LLM generates
class ResearchResponse(BaseModel):
    topic:str
    summary: str
    sources: list[str]
    tools_used: list[str]

#load environment variables
load_dotenv()

#create our llm variable to speak with Claude or OpenAI
llm = ChatOpenAI(model="gpt-4o-mini")

#create a parser of the same type as our class
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

#create a prompt template to feed to our LLM
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
                You are a research assistant that will help generate a research paper.
                Answer the user query and use the necesssary tools.
                Wrap the output in this format and provide no other text\n{format_instructions}
            """
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}")
    ]

    #partially fill in the prompt by passing the format instructions
).partial(format_instructions=parser.get_format_instructions())


#list of tools
tools = [save_tool]

#create an agent variable with an llm, prompt, and tools
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,

    #should equal [] if tools is empty
    tools=tools,
)

#tools should equal [] before we pass them into our agent
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("What can I help you research? - ")
raw_response = agent_executor.invoke({"query": query})

print(raw_response)

#if we get an error from our structured response print an error message
try:
    structured_response = parser.parse(raw_response.get("output"))
    print(structured_response.topic)
except Exception as exception:
    print("Error parsing response", exception, "Raw Response - ", raw_response)