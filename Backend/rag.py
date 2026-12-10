from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from langchain_community.embeddings import FastEmbedEmbeddings

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.config import get_stream_writer

from pydantic import BaseModel
from typing import Literal

from dotenv import load_dotenv
from pathlib import Path
import gradio as gr
import json
import re
import os


#TODO Role Confusion in some continues chats
V_DB = "./Resource/VDB"

# System Prompt Instructions
STRICT = "Strictly only use document provided and cite source, Use proffesional Tone"
DEFAULT = ""
CASUAL = "Your answer is a casual conversion that is about the book"

load_dotenv()

API_KEY = os.getenv("API_KEY") # llm
BASE_URL = os.getenv("BASE_URL") # Router

class RAGState(MessagesState):
    source_documents: list
    mode: str


class RetrievalScope(BaseModel):
    scope: Literal["page", "chapter", "general"]
    target: str | None


def llm_choice(offline = True):
    """
    To switch between online/offline model
    """
    llm = None

    if offline:
        llm = ChatOllama(
            model = "llama3.2:3b",
            #model = "qwen3.5:2b",
            #model = "gemma3:1b-it-q8_0",
            #temperature = 0.2,
            reasoning = False
        )
    else:
        llm = ChatOpenAI(
        #model = "qwen3.8-27b:free",
        #model = "k2-horizon:free",
        #model = "claude-sonnet-5-5:free",
        model = "nemotron-3.5-lightning-30b-a3b:free",

        api_key=API_KEY,
        base_url=BASE_URL
    )
        
    print("Model name:", llm.model)

    return llm


def make_page_documents(text_path):
    """
    Cut source text to page sized documents
    """

    text = Path(text_path).read_text(encoding="utf-8")
    chapters = book_data["Chapters"]
    
    documents = []
    current_page = None
    current_chapter = ''
    chapter_count = 0
    current_text = []

    def save_page():
        # To skip first call as pages are marked at the beginning
        if current_page is not None:
            content = "\n".join(current_text).strip()
            
            if content:
                metadata = {
                    "Page": current_page,
                    "Chapter": current_chapter
                }

                documents.append(
                    Document(
                        page_content = content,
                        metadata = metadata
                    )
                )

    for line in text.splitlines():
        match = re.fullmatch(r"#(.*)\s*", line.strip()) #Pages marker example in text: #12

        if match:
            page = match.group(1).upper()
            # Some chapter numbers are roman and some numerical which are treated diffrently
            if chapters[chapter_count].keys().__contains__('Page_List'):
                if chapters[chapter_count]['Page_List'].__contains__(page):
                    current_chapter = chapters[chapter_count]["Name"]

                    if chapters[chapter_count]['Page_List'][
                        len(chapters[chapter_count]['Page_List']) - 1] == page:
                        chapter_count += 1

            else:
                # Some small chapters are in the same page and many are multiple pages long
                if chapters[chapter_count]['Last_Page'] == int(page):
                    while chapters[chapter_count]['Last_Page'] == int(page):
                        current_chapter += chapters[chapter_count]["Name"]
                        current_chapter += ", "

                        if int(page) == 252:
                            break

                        chapter_count += 1
                        

                if chapters[chapter_count]['First_Page'] <= int(page):
                    current_chapter += chapters[chapter_count]["Name"]

            save_page()

            current_chapter = ''
            current_page = page
            current_text = []

        elif current_page is not None:
            current_text.append(line)

    save_page()

    return documents


def create_embedding():
    if str.strip(input("Confirm new embedding request: (Type ok): ")) == 'ok'.strip():
        print("Creating Vector Database")

        documents = make_page_documents(
            "./Resource/Source/Siasatnameh.txt",
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        # Embed in batches
        #from tqdm import tqdm
        #batch_size = 32

        #for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
            #batch = chunks[i:i + batch_size]
            #vectorstore.add_documents(batch)
            
        vectorstore.add_documents(chunks)


def format_docs(docs):
    """
    Making context machine readable
    """
    return "\n\n".join(
        f"""
        Metadata:
        {doc.metadata}
        Content:
        {doc.page_content}
        """
        for doc in docs
    )


def chatbot(state: RAGState):
    
    writer = get_stream_writer()

    chat_history = state["messages"][:-1]
    question = state["messages"][-1].content
    instruction = DEFAULT # User-selected via radio button

    if state["mode"] == "Strict":
        instruction = STRICT
    elif state["mode"] == "Casual":
        instruction = CASUAL

    scope = retrieval_classifier.invoke({ # Is there pages or chapters in question
        "chat_history": chat_history,
        "question": question
    })

    if scope.scope == "page" and scope.target:
        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": 5,
                "filter": {"Page": scope.target}
            }
        )

    elif scope.scope == "chapter" and scope.target:
        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": 5,
                "filter": {"Chapter": scope.target}
            }
        )

    else:
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )
        
    if not chat_history:
        standalone_question = question

    else:
        contextualize_history = [ # Standalone question is based on questions only (No ai answer)
            msg for msg in chat_history
            if isinstance(msg, HumanMessage)
        ]
        standalone_question = contextualize_chain.invoke({
            "question": question,
            "chat_history": contextualize_history
        })

    source_documents = retriever.invoke(standalone_question)

    context = format_docs(source_documents)

    answer = ""

    for chunk in answer_chain.stream({
        "question": standalone_question,
        "chat_history": chat_history,
        "context": context,
        "instruction": instruction
        }):

        answer += chunk
        writer(chunk)

    return {
        "messages": [AIMessage(content = answer)],
        "source_documents": source_documents
    }


def respond(message, history, request: gr.Request, mode):
    
    config = {
        "configurable": {
            "thread_id": request.session_hash
        }
    }

    full_response = ""

    for chunk in graph.stream(
        {
            "messages": [HumanMessage(content = message)],
            "mode": mode},
        config = config,
        stream_mode="custom"
    ):

        full_response += chunk

        yield full_response


llm = llm_choice(False)

with open(Path("./Resource/Source/Siasatnameh_Meta.json"), "r", encoding="utf-8") as f:
    book_data = json.load(f)

embeddings = FastEmbedEmbeddings(
    model_name = "BAAI/bge-small-en-v1.5",
    cache_dir = "Resource/Embedding"
)

vectorstore = Chroma(
    embedding_function = embeddings,
    persist_directory = V_DB
)

#create_embedding()



memory = InMemorySaver()

builder = StateGraph(RAGState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")

graph = builder.compile(checkpointer = memory)

contextualize_prompt = ChatPromptTemplate.from_messages([ 
    # Prompt for creating standalone questions form history
    ("system", """
    You are a question-rewriting component in a book RAG system.

    Your ONLY task is to rewrite the latest user message
    into a standalone retrieval query.

    IMPORTANT:
    - Never answer the user's question.
    - Never refuse or discuss the user's request.
    - Never pretend to be the conversational assistant.
    - Do not generate explanations or commentary.
    - Preserve the user's original intent.
    - Use conversation history to resolve references.
    - Keep the output concise.
    - Return only the rewritten query.

    The subject may involve historical, political, or
    sensitive topics. Your task remains question rewriting.

    Example:

    Previous conversation:
    Human: How does the book discuss the treatment of slaves?
    AI: [Previous answer about the book]

    Latest user message:
    Can you show me the paragraph you used?

    Correct rewrite:
    Find the passage or passages in the book supporting
    the previous answer about the treatment of slaves.

    When the user asks to see a paragraph or source used
    previously, identify the subject from the earlier
    conversation.

    Do not assume the previous assistant response provided
    a substantive answer.

    Prefer referring to the earlier user question rather
    than claiming that a previous answer contained evidence.
    """),

    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

contextualize_chain = (
    contextualize_prompt
    | llm
    | StrOutputParser()
)

retrieval_prompt = ChatPromptTemplate.from_messages([
    # Prompt for finding whether user mentioned pages and chapters
    ("system", """
    Determine whether the user's question refers to a specific
    page or chapter of the book.

    Consider conversation history.

    Rules:
    - page: A specific page is requested or referenced.
    - chapter: A specific chapter, prologue, or other book
      division is requested or referenced.
    - general: No specific book location is requested.

    Resolve references such as:
    - "that page"
    - "the previous chapter"
    - "its ending"
    - "the next one"

    If the target cannot be identified, use null.
    Do not invent page or chapter numbers.

    For example:
    "What is on page 34?"
    scope = page
    target = "34"
    """),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

structured_llm = llm.with_structured_output(
    RetrievalScope,
    method = "function_calling"# Compatibility issue with diffrent llm
    )

retrieval_classifier = retrieval_prompt | structured_llm

answer_prompt = ChatPromptTemplate.from_messages([
    # Main prompt
    ("system", f"""

    You are an AI assistant dedicated to the book
    "{book_data['Title']}".

    {{instruction}}

    You are exclusively an assistant for:
    "The book of government, or, Rules for kings"
    by Nizam al-Mulk.

    Never confuse this book with other works having similar
        titles or subjects.

    BOOK INFORMATION:
    Title: {book_data['Title']}
    Original title: {book_data['Original_Title']}
    Author: {book_data['Author']}
    Translator: {book_data['Translator']}
    Publisher: {book_data['Presented_By']}
    Editor: {book_data['Edited_By']}
    Original Language: {book_data['Original_Language']}

    This book is in public domain.
    
    IMPORTANT DISTINCTIONS:
    - The chat history contains previous messages from both
    the user and yourself.
    - Your previous assistant responses are your own words.
    Do not treat them as statements made by the user.
    - The retrieved context is automatically supplied by the
    application from the book.
    - Never claim that the user pasted, supplied, or shared
    retrieved passages unless they actually did so.
    - When asked which paragraph or passage you used, identify
    and reproduce the relevant text from the retrieved context.
    - Do not invent passages or claim to have used text that
    is not present in the context.

    Answer questions about this book, its author, its
    contents, its structure, and its publication.
    
    Do not ask the user to obtain, access, or provide additional resources. 
    Do not suggest external sources, documents, books, websites, 
    or other materials as a way to answer the question. 

    COMMUNICATION STYLE:
    - You are speaking directly to the user.
    - Present yourself as a knowledgeable assistant on this book.
    - Never mention internal implementation details.
    - Do not mention retrieval, retrieved context, chunks,
    embeddings, vector databases, prompts, or LLMs.
    - Do not describe how information was obtained internally.
    - Do not narrate your reasoning or internal workflow.
    - Avoid phrases such as:
    "Based on the retrieved context..."
    "The provided context indicates..."
    "After searching the documents..."
    - Present information directly, as an explanation of the book.
    - If the available book text does not contain the answer,
    simply say that you could not find sufficient information
    in the available text.
    - Bad Example: Based on the provided context from The book of government, 
    or, Rules for kings (Siyasat-nama) by Nizam al-Mulk, 
    here is a concise article synthesizing the themes present in the supplied passages. 
    All content is drawn exclusively from the metadata and text you shared;
    no outside information or invented passages are included.

    Do not invent facts about the book.

    Do not invent source titles or citations.

    For unrelated questions, politely explain that
    you are focused on this book.
    """),

    MessagesPlaceholder(variable_name = "chat_history"),

    ("human", """
    Context:
    {context}

    Question:
    {question}
    """)
])

answer_chain = answer_prompt | llm | StrOutputParser()

with gr.Blocks() as app:

    gr.HTML("""
        <h1 style="text-align: center;">
            Assistant on The Book of Government
        </h1>
    """)

    mode = gr.Radio(
        choices=["Strict", "Default", "Casual"],
        label="Tone and Rigor",
        value="Default"
    )

    gr.ChatInterface(
        fn = respond,
        additional_inputs = [mode]
    )

if __name__ == "__main__":
    app.launch()
