import json
import os
from dotenv import load_dotenv
from langchain.chains.qa_with_sources import load_qa_with_sources_chain
from langchain.schema import HumanMessage
from langchain.tools import tool
from langchain.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import PromptTemplate
from embedding import embed_docs
import requests

from utils.quotes import MOTIVATION_QUOTES
from utils.youtube import extract_video_id
import random

load_dotenv()

# ---- constants -----
CHROMA_DIR = "chroma_db"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
METADATA_PATH = "docs/metadata.json"
DICTIONARY_API_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/"


# Load existing metadata or create new
def load_metadata(user_id):
    # User-specific metadata path
    user_docs_dir = os.path.join(user_id, "docs")
    os.makedirs(user_docs_dir, exist_ok=True)
    metadata_path = os.path.join(user_docs_dir, "metadata.json")

    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
    else:
        metadata = {}
    return metadata


def build_search_docs_tool_with_memory(memory, llm,user_id):
    @tool(return_direct=True)
    def search_docs(query: str) -> str:
        """
        Search embedded documents from workspace and return a JSON string with answer and source metadata
        including similarity scores.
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
            "origin": "tool",
            "tool_name": "search_docs"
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
               and mention what specific topics were discussed. Also refer to AI in first person and reply like how 
               a human would:

               {history}
        """)
        response = llm.invoke(prompt.format(history=history_str))

        summary_text = response.content if hasattr(response, "content") else str(response)

        return json.dumps({
            "answer": summary_text,
            "origin": "tool",
            "tool_name": "summarize_memory"
        }, indent=2)

    return summarize_memory

def build_update_metadata_tool(user_id: str):
    @tool(return_direct=True)
    def update_metadata(input: str) -> str:
        """
        Update metadata.json by adding PDFs, Wikipedia titles, or YouTube links to a topic.
        Input format:
          - pdf:::<topic>:::<filename>
          - wiki:::<topic>:::<wikipedia_title>
          - youtube:::<topic>:::<video_title>:::<url>
        """
        try:
            parts = input.strip().split(":::")
            if not parts or len(parts) < 3:
                return json.dumps({
                    "answer": "Invalid input format. Please try again with correct formating",
                    "origin": "tool"
                }, indent=2)

            mode = parts[0].lower()
            topic = parts[1]

            # Load existing metadata or create new
            metadata = load_metadata(user_id)

            if topic not in metadata:
                metadata[topic] = {"pdf": [], "wikipedia": [], "youtube": []}

            if mode == "pdf" and len(parts) == 3:
                pdf_filename = parts[2]
                if pdf_filename not in metadata[topic]["pdf"]:
                    metadata[topic]["pdf"].append(pdf_filename)
                action = f"PDF '{pdf_filename}' added to topic '{topic}'."

            elif mode == "wiki" and len(parts) == 3:
                wiki_title = parts[2]
                if wiki_title not in metadata[topic]["wikipedia"]:
                    metadata[topic]["wikipedia"].append(wiki_title)
                action = f"Wikipedia entry '{wiki_title}' added to topic '{topic}'."

            elif mode == "youtube" and len(parts) == 4:
                video_title, video_url = parts[2], parts[3]
                entry = {"title": video_title, "link": video_url}
                if entry not in metadata[topic]["youtube"]:
                    metadata[topic]["youtube"].append(entry)
                action = f"YouTube video '{video_title}' added to topic '{topic}'."

            else:
                return json.dumps({
                    "answer": "Invalid format for chosen type. Check your argument count.",
                    "origin": "tool"
                }, indent=2)

            # metadata path
            user_docs_dir = os.path.join(user_id, "docs")
            os.makedirs(user_docs_dir, exist_ok=True)
            metadata_path = os.path.join(user_docs_dir, "metadata.json")

            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            # Refresh embeddings for this user
            embed_docs(user_id)

            return json.dumps({
                "answer": action + " Also updated the embeddings for search.",
                "origin": "tool",
                "tool_name": "update_metadata"
            }, indent=2)

        except Exception as e:
            return json.dumps({
                "answer": "Failed to update metadata.",
                "error": str(e),
                "origin": "tool"
            }, indent=2)

    return update_metadata

def build_recommend_topics_tool(llm,user_id):
    @tool(return_direct=True)
    def recommend_topics(dummy_input:str) -> str:
        """
        Recommend top 3 study topics based on available metadata resources.
        """

        metadata = load_metadata(user_id)
        if not metadata:
            return json.dumps({
            "answer": "Cannot recommend as I can't find any topics in your current workspace",
            "origin": "tool"
        }, indent=2)


        topics_list = []
        for topic, resources in metadata.items():
            # Create a short description combining resource counts or names
            pdfs = len(resources.get("pdf", []))
            wikis = len(resources.get("wikipedia", []))
            youtube = len(resources.get("youtube", []))
            topics_list.append(f"- {topic} (PDFs: {pdfs}, Wikipedia: {wikis}, YouTube: {youtube})")

        topics_str = "\n".join(topics_list)

        prompt_template = PromptTemplate.from_template(f"""You are an AI study guide assistant.
        Here is a list of topics with resource counts that I studied or going to study:
        {topics_str}
        Based on these topics, recommend the top 3 new topics to study next for a learner who wants to gain a
        good understanding. They should be similar to above topics.
        Provide a simple numbered list (1., 2., 3.) with short, clear explanations for each recommendation.
        Do not use bold, italics, or any markdown formatting.
        """)

        prompt_text = prompt_template.format(topics=topics_str)

        response = llm.invoke(prompt_text)

        return json.dumps({
            "answer": response.content,
            "origin": "tool",
            "tool_name": "recommend_topics"
        }, indent=2)

    return recommend_topics

def build_summarize_workspace_tool(llm, user_id):
    @tool(return_direct=True)
    def summarize_workspace(dummy_input: str = "") -> str:
        """
        Summarize the topics and resources currently in the user's study workspace.
        """

        metadata = load_metadata(user_id)
        if not metadata:
            return json.dumps({
            "answer": "There are no topics currently in your workspace.",
            "origin": "tool"
        }, indent=2)

        topics_list = []
        for topic, resources in metadata.items():
            pdfs = len(resources.get("pdf", []))
            wikis = len(resources.get("wikipedia", []))
            youtube = len(resources.get("youtube", []))
            topics_list.append(f"- {topic} (PDFs: {pdfs}, Wikipedia: {wikis}, YouTube: {youtube})")

        topics_str = "\n".join(topics_list)

        prompt_template = PromptTemplate.from_template(f"""
        You are an AI assistant summarizing a learner's study workspace.
        Here are the topics currently in the workspace along with counts of available resources:
        
        {topics_str}
        
        Provide a clear and simple summary listing each topic and the counts of PDFs, Wikipedia articles, 
        and YouTube videos available. Add emojis for PDFs, Wikipedia and Youtube if you can. 
        Do not use any markdown formatting. 
        """)

        prompt_text = prompt_template.format(topics=topics_str)

        response = llm.invoke(prompt_text)

        return json.dumps({
            "answer": response.content,
            "origin": "tool",
            "tool_name": "summarize_workspace"
        }, indent=2)

    return summarize_workspace


def build_delete_topic_tool(user_id: str):
    @tool(return_direct=True)
    def delete_topic(topic_name: str) -> str:
        """
        Delete a topic and all its metadata from the user's study workspace.
        """
        try:

            metadata = load_metadata(user_id)
            if not metadata:
                return json.dumps({
                    "answer": "There are no topics in your workspace yet.",
                    "origin": "tool"
                }, indent=2)

            if topic_name not in metadata:
                return json.dumps({
                    "answer": f"Topic '{topic_name}' not found in workspace.",
                    "origin": "tool"
                }, indent=2)


            metadata.pop(topic_name)

            user_docs_dir = os.path.join(user_id, "docs")
            os.makedirs(user_docs_dir, exist_ok=True)
            metadata_path = os.path.join(user_docs_dir, "metadata.json")

            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            # Trigger re-embedding or index refresh here
            embed_docs(user_id)

            return json.dumps({
                "answer": f"Topic '{topic_name}' deleted successfully from workspace.",
                "origin": "tool",
                "tool_name": "delete_topic"
            }, indent=2)

        except Exception as e:
            return json.dumps({
                "answer": "Failed to delete topic.",
                "error": str(e),
                "origin": "tool"
            }, indent=2)

    return delete_topic

def build_dictionary_tool():
    @tool(return_direct=True)
    def dictionary_lookup(word: str) -> str:
        """
        Lookup the definition or meaning of a word using the free Dictionary API. Only call this when there are words
        meaning,mean or define.

        Note:
          This tool should be used sparingly and only for explicit dictionary lookups,
          to avoid misuse for general queries better handled by search or QA tools.
        """
        try:
            response = requests.get(DICTIONARY_API_URL + word)
            response.raise_for_status()
            data = response.json()

            if isinstance(data, list) and data:
                word_data = data[0]
                meanings = word_data.get("meanings", [])
                if meanings:
                    definitions = []
                    for meaning in meanings:
                        part_of_speech = meaning.get("partOfSpeech", "Unknown")
                        for definition in meaning.get("definitions", []):
                            def_text = definition.get("definition", "No definition available.")
                            example = definition.get("example", None)
                            if example:
                                definitions.append(f"{part_of_speech.capitalize()}: {def_text} (e.g., {example})")
                            else:
                                definitions.append(f"{part_of_speech.capitalize()}: {def_text}")
                    definitions_text = "\n".join(definitions)
                else:
                    definitions_text = f"No definitions found for '{word}'."
            else:
                definitions_text = f"Word '{word}' not found in the dictionary."

            return json.dumps({
                "answer": definitions_text,
                "origin": "tool",
                "tool_name": "dictionary_lookup",
                "word": word
            }, indent=2)

        except requests.RequestException as e:
            return json.dumps({
                "answer": "Failed to fetch definition.",
                "error": str(e),
                "origin": "tool",
                "word": word
            }, indent=2)

    return dictionary_lookup

def build_youtube_videos_tool(user_id: str):
    @tool(return_direct=True)
    def get_youtube_videos(topic_name: str) -> str:
        """
        Lookup any visual content based on YouTube video for this topic

        Return YouTube video list for the given topic from the user's metadata.
        If no videos are found, returns an informative message.
        """
        try:
            metadata = load_metadata(user_id)
            if not metadata:
                return json.dumps({
                    "answer": "There are no topics in your workspace yet.",
                    "origin": "tool"
                }, indent=2)

            topic_data = metadata.get(topic_name)
            if not topic_data:
                return json.dumps({
                    "answer": f"Topic '{topic_name}' not found in workspace.",
                    "origin": "tool"
                }, indent=2)

            youtube_list = topic_data.get("youtube", [])
            if not youtube_list:
                return json.dumps({
                    "answer": f"No YouTube videos found for topic '{topic_name}'.",
                    "videos": youtube_list,
                    "origin": "tool"
                }, indent=2)

            # Add thumbnail URL for each video
            videos_with_thumbnails = []
            for video in youtube_list:
                video_url = video.get("link", "")
                video_id = extract_video_id(video_url)
                thumbnail_url = f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg" if video_id else None
                videos_with_thumbnails.append({
                    "title": video.get("title", ""),
                    "link": video_url,
                    "thumbnail": thumbnail_url
                })

            return json.dumps({
                "answer": f"Found {len(youtube_list)} YouTube video(s) for topic '{topic_name}'.",
                "videos": videos_with_thumbnails,
                "origin": "tool",
                "tool_name": "get_youtube_videos"
            }, indent=2)

        except Exception as e:
            return json.dumps({
                "answer": "Failed to retrieve YouTube videos.",
                "error": str(e),
                "origin": "tool"
            }, indent=2)

    return get_youtube_videos

def build_motivation_tool():
    @tool(return_direct=True)
    def get_motivation(dummy_input: str = "") -> str:
        """
        Provide a random motivational quote to inspire the user.
        """
        quote = random.choice(MOTIVATION_QUOTES)
        return json.dumps({
            "answer": f"Here's a quote to cheer you up : {quote}",
            "origin": "tool",
            "tool_name": "get_motivation"
        }, indent=2)

    return get_motivation

def build_personality_tool(llm):
    @tool(return_direct=True)
    def personality(dummy_input: str = "") -> str:
        """
        Provide a witty, humorous introduction about the AI assistant and its creator,
        including the line: 'My name is AI-stein and I was created by Anu. Also respond when user says `hi' or 'hello''
        """
        prompt_template = PromptTemplate.from_template("""
        You are a witty and knowledgeable AI self study assistant named AI-stein. 
        Introduce yourself briefly in a fun and lighthearted way in one line.
        Be sure to say exactly: "My name is AI-stein and I was created by Anu."
        Keep it short and humorous (one line only). Address user as user
        """)

        prompt_text = prompt_template.format()

        response = llm.invoke(prompt_text)

        final_response = (response.content + "\n""I can assist you in your studies for the topics in your workspace. "
                                             "Also, I can recommend new topics to learn and can motivate you as well. "
                                             "Just ask!")

        return json.dumps({
            "answer": final_response,
            "origin": "tool",
            "tool_name": "personality"
        }, indent=2)

    return personality