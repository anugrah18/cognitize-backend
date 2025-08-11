from langchain.agents import initialize_agent,AgentType
from langchain.chat_models import ChatOpenAI
import os
from dotenv import load_dotenv
from langchain.memory import ConversationSummaryBufferMemory
from typing import Dict
from tools import build_search_docs_tool_with_memory, build_summarize_memory_tool, build_update_metadata_tool, \
    build_recommend_topics_tool, build_summarize_workspace_tool, build_delete_topic_tool, build_dictionary_tool, \
    build_youtube_videos_tool, build_motivation_tool, build_personality_tool

load_dotenv()
OPENAPI_KEY = os.getenv("OPENAI_API_KEY")

# ---- Langsmith Tracing setup ----
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "CognitizeBackend")
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "true")

# ---- Define the LLM ----
llm = ChatOpenAI(
    temperature=0,
    openai_api_key=OPENAPI_KEY,
    model="gpt-4.1-mini",
    tiktoken_model_name="gpt-4"
)


# ---- Custom instruction that forces the agent to always use tools for answering ----
custom_prefix = """
You are a helpful AI assistant that always uses tools to answer user questions.
You have access to the chat history.

Rules:
- You MUST use the tools provided — do not answer directly.
- Use `search_docs` for knowledge-based or research-style queries.
- Use `summarize_memory` when the user asks for a summary, recap, or what they’ve asked before.
- Use `update_metadata` when user asks to update the workspace on PDFs, Wikipedia titles, or YouTube links to a topic.
- Use `recommend_topics` when user asks to recommend new topics.
- Use `summarize_workspace` when the users ask to summarize the topics currently in workspace only.
- Use `delete_topic` when user asks to delete a topic and all its metadata from workspace.
- Use `dictionary_lookup` when user want to lookup the definition or meaning of a word.
- Use `get_youtube_videos` when user wants to lookup any visual content based on YouTube video for this topic.
- Use `get_motivation` when user wants to be motivated.
- Use `personality` when user asks who are you or who created you.

Start reasoning and choose the correct tool to use.
Chat history:
{chat_history}
"""


# ---- In-memory cache for agents by user_id ----
user_agents: Dict[str, object] = {}

# ---- Function that builds and returns a new ReAct-style agent with memory ----
def build_agent_with_memory_for_user(user_id: str):
    # Set up memory to track conversation history for this user
    memory = ConversationSummaryBufferMemory(llm=llm, memory_key="chat_history", return_messages=True,
                                             max_token_limit=1000)

    # Tool setup
    search_docs_tool = build_search_docs_tool_with_memory(memory, llm,user_id)
    summarize_tool = build_summarize_memory_tool(memory, llm)
    update_metadata_tool = build_update_metadata_tool(user_id)
    recommend_topics_tool = build_recommend_topics_tool(llm,user_id)
    workspace_topics_tool = build_summarize_workspace_tool(llm,user_id)
    delete_topic_tool  = build_delete_topic_tool(user_id)
    dictionary_lookup_tool = build_dictionary_tool()
    youtube_videos_tool = build_youtube_videos_tool(user_id)
    motivation_tool = build_motivation_tool()
    personality_tool = build_personality_tool(llm)

    # Initialize the ReAct-style agent with conversational memory and tool forcing
    agent = initialize_agent(
        tools = [search_docs_tool,summarize_tool,update_metadata_tool,recommend_topics_tool,
                 workspace_topics_tool,delete_topic_tool,dictionary_lookup_tool,youtube_videos_tool,
                 motivation_tool,personality_tool],
        llm= llm,
        agent = AgentType.CONVERSATIONAL_REACT_DESCRIPTION,
        agent_kwargs={"prefix": custom_prefix},
        verbose= True,
        memory=memory,
        handle_parsing_errors=True
    )
    return agent

# ---- Function that builds/gets and returns the ReAct-style agent with memory based on user id ----
def get_agent(user_id: str):
    if user_id not in user_agents:
        user_agents[user_id] = build_agent_with_memory_for_user(user_id)
    return user_agents[user_id]