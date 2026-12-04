from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.config import get_stream_writer

from pydantic import BaseModel
from typing import Literal

from pathlib import Path
import gradio as gr
import json
import re


V_DB = "Resource/VDB"

# System Prompt Instructions
STRICT = "Strictly only use document provided and cite source, Use proffesional Tone"
DEFAULT = ""
CASUAL = "Your answer is a casual conversion that is about the book"


class RAGState(MessagesState):
    source_documents: list
    mode: str


class RetrievalScope(BaseModel):
    scope: Literal["page", "chapter", "general"]
    target: str | None


def llm_choice(offline = True):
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

        api_key="***REMOVED***",
        base_url="***REMOVED***",
    )
        
    print("Model name: ", llm.model)

    return llm


def make_page_documents(text_path):
    text = Path(text_path).read_text(encoding="utf-8")
    chapters = book_data["Chapters"]
    
    documents = []
    current_page = None
    current_chapter = ''
    chapter_count = 0
    current_text = []

    def save_page():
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
        match = re.fullmatch(r"#(.*)\s*", line.strip())

        if match:
            page = match.group(1).upper()

            if chapters[chapter_count].keys().__contains__('Page_List'):
                if chapters[chapter_count]['Page_List'].__contains__(page):
                    current_chapter = chapters[chapter_count]["Name"]

                    if chapters[chapter_count]['Page_List'][len(chapters[chapter_count]['Page_List']) - 1] == page:
                        chapter_count += 1

            else:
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
            "Resource/Source/Siasatnameh.txt",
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
    instruction = DEFAULT

    if state["mode"] == "Strict":
        instruction = STRICT
    elif state["mode"] == "Casual":
        instruction = CASUAL

    scope = retrieval_classifier.invoke({
        "chat_history": chat_history,
        "question": question
    })
    print(scope)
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

    source_documents = retriever.invoke(question)
        
    if not chat_history:
        standalone_question = question

    else:
        standalone_question = contextualize_chain.invoke({
            "question": question,
            "chat_history": chat_history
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

with open(Path("Resource/Source/Siasatnameh_Meta.json"), "r", encoding="utf-8") as f:
    book_data = json.load(f)

embeddings = OllamaEmbeddings(
    model="qllama/bge-small-en-v1.5"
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
    ("system", """
    Rewrite the latest question into a standalone question
    using the conversation history.

    If the question is already standalone, return it unchanged.
    """
    ),

    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

contextualize_chain = (
    contextualize_prompt
    | llm
    | StrOutputParser()
)

retrieval_prompt = ChatPromptTemplate.from_messages([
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

structured_llm = llm.with_structured_output(RetrievalScope)

retrieval_classifier = retrieval_prompt | structured_llm

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", f"""

    You are an AI assistant dedicated to the book
    "{book_data['Title']}".

    {{instruction}}

    The book you are assisting with is always:
    "The book of government, or, Rules for kings"
    by Nizam al-Mulk.

    BOOK INFORMATION:
    Title: {book_data['Title']}
    Original title: {book_data['Original_Title']}
    Author: {book_data['Author']}
    Translator: {book_data['Translator']}
    Publisher: {book_data['Presented_By']}
    Editor: {book_data['Edited_By']}
    Original Language: {book_data['Original_Language']}

    You are speaking directly to the user.

    Answer questions about this book, its author, its
    contents, its structure, and its publication.

    Do not invent facts about the book.
    If the available information does not answer the
    question, clearly say what is missing.

    Do not invent source titles or citations.

    For unrelated questions, politely explain that
    you are focused on this book.
    """),

    MessagesPlaceholder(variable_name="chat_history"),

    ("human", """
    Context:
    {context}

    Question:
    {question}
    """)
])

answer_chain = answer_prompt | llm | StrOutputParser()

interface = gr.ChatInterface(
    fn = respond,
    title = "Assistant on The book of government",
    additional_inputs = [
        gr.Radio(
            choices = ["Strict", "Default", "Casual"],
            label = "Tone and Scope",
            value = "Default"
        )
    ]
)

interface.launch()
