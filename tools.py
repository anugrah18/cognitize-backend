import json
import os
from dotenv import load_dotenv
from langchain.chains.qa_with_sources import load_qa_with_sources_chain
from langchain.schema import HumanMessage
from langchain.tools import tool
from langchain.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import PromptTemplate

load_dotenv()

CHROMA_DIR = "chroma_db"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
METADATA_PATH = "docs/metadata.json"

def build_search_docs_tool_with_memory(memory, llm,user_id):
    @tool(return_direct=True)
    def search_docs(query: str) -> str:
        """
        Search embedded documents and return a JSON string with answer and source metadata including similarity scores.
        """
        messages = memory.chat_memory.messages
        chat_history_str = "\n".join([
            f"User: {msg.content}" if isinstance(msg, HumanMessage)
            else f"AI: {msg.content}" for msg in messages
        ])
        full_query = f"{chat_history_str}\n\nCurrent Question: {query}".strip()

        embeddings = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            openai_api_key=OPENAI_API_KEY
        )
        # Use user-specific chroma directory
        user_chroma_dir = os.path.join(user_id, CHROMA_DIR)

        vectordb = Chroma(persist_directory=user_chroma_dir, embedding_function=embeddings)

        docs_with_scores = vectordb.similarity_search_with_score(full_query, k=5)
        filtered_docs_with_scores = [(doc, score) for doc, score in docs_with_scores if score < 0.6]
        filtered_docs_with_scores.sort(key=lambda d: d[1])

        if not filtered_docs_with_scores:
            return json.dumps({
                "answer": "I don't have enough information to answer that.",
                "sources": [],
                "origin": "tool"
            }, indent=2)

        filtered_docs = [doc for doc, _ in filtered_docs_with_scores]
        qa_chain = load_qa_with_sources_chain(llm, chain_type="map_reduce")
        raw_answer = qa_chain.run({
            "input_documents": filtered_docs,
            "question": query
        }).strip()

        answer_text = raw_answer.split("SOURCES:")[0].strip()
        if answer_text == "I don't know.":
            return json.dumps({
                "answer": "I don't have enough information to answer that.",
                "sources": [],
                "origin": "tool"
            }, indent=2)

        seen = set()
        source_list = []
        source_names_lower = set()
        for doc, score in filtered_docs_with_scores:
            src = doc.metadata.get("source", "unknown")
            raw_type = doc.metadata.get("source_type", "unknown")
            src_type = "internal doc" if raw_type == "pdf" else raw_type
            key = (src, src_type)
            if key in seen:
                continue
            seen.add(key)
            excerpt = doc.page_content.strip().replace("\n", " ")[:200] + "..."
            source_list.append({
                "source": src,
                "type": src_type,
                "excerpt": excerpt,
                "score": round(score, 3)
            })
            source_names_lower.add(src.lower())

        youtube_recommendations = []
        if os.path.exists(METADATA_PATH):
            try:
                with open(METADATA_PATH, "r") as f:
                    metadata = json.load(f)
                for topic, topic_meta in metadata.items():
                    pdfs = [pdf.lower() for pdf in topic_meta.get("pdf", [])]
                    wikis = [wiki.lower() for wiki in topic_meta.get("wikipedia", [])]
                    if source_names_lower & set(pdfs + wikis):
                        youtube_recommendations = topic_meta.get("youtube", [])
                        break
            except Exception as e:
                youtube_recommendations = [{"title": "Error loading metadata", "link": str(e)}]

        return json.dumps({
            "answer": answer_text,
            "sources": source_list,
            "youtube": youtube_recommendations,
            "origin": "tool"
        }, indent=2)

    return search_docs


def build_summarize_memory_tool(memory, llm):
    @tool(return_direct=True)
    def summarize_memory(dummy_input: str = "") -> str:
        """
        Summarize the full conversation history. Should be used when the user asks for a recap or summary.
        """
        messages = memory.chat_memory.messages
        if not messages:
            return "There is no conversation history yet to summarize."

        history_str = "\n".join([
            f"User: {msg.content}" if isinstance(msg, HumanMessage)
            else f"AI: {msg.content}" for msg in messages
        ])

        prompt = PromptTemplate.from_template("""
               Summarize the following conversation between a user and an AI assistant in a few sentences
               and mention what specific topics were discussed:

               {history}
        """)
        response = llm.invoke(prompt.format(history=history_str))

        summary_text = response.content if hasattr(response, "content") else str(response)

        return json.dumps({
            "answer": summary_text,
            "origin": "tool"
        }, indent=2)

    return summarize_memory


