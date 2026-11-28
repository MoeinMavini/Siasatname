from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.config import get_stream_writer

import gradio as gr
import pymupdf
import glob

V_DB = "Resource/VDB"

CSS = """
.message {
    direction: rtl !important;
    text-align: right !important;
}

.chatbot{
    direction: rtl !important;
    text-align: right !important;
    text-align-last: right !important;
}

.message-bubble,
.message-bubble p,
.message-bubble li {
    direction: rtl !important;
    text-align: right !important;
    text-align-last: right !important;
}

/* Lists and bullet points */
.message-bubble ul,
.message-bubble ol {
    direction: rtl !important;
    padding-right: 1.5em !important;
    padding-left: 0 !important;
    margin-right: 0 !important;
    margin-left: 0 !important;
}

.message-bubble li {
    text-align: right !important;
}

.description {
    text-align: center !important;
    width: 100%;
}

.gradio-container .prose {
    text-align: center !important;
}

textarea {
    direction: rtl !important;
    text-align: right !important;

.gradio-container {
    direction: rtl;
}
}
"""

pdf_files = glob.glob("Resource/Source/*.pdf")

llm = ChatOpenAI(
    model = "qwen3.8-27b:free",
    api_key="***REMOVED***",
    base_url="***REMOVED***",
)

#llm = ChatOllama(
    #model = "qwen3.5:2b",
    #model = "qwen3.5:0.8b",
    #temperature = 0.2,
    #reasoning = False
#)

documents = []

for file in pdf_files:
    with pymupdf.open(file) as pdf:
        for _, page in enumerate(pdf):
            text = page.get_text()

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file,
                    }
                )
            )

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

embeddings = OllamaEmbeddings(
    model="qllama/bge-small-en-v1.5"
)

vectorstore = Chroma(
    embedding_function=embeddings,
    persist_directory=V_DB
)

def create_embedding():
    if str.strip(input("Confirm new embedding request: (Type ok): ")) == 'ok':
        print("Creating Vector Database")

        # Embed in batches
        #from tqdm import tqdm
        #batch_size = 32

        #for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
            #batch = chunks[i:i + batch_size]
            #vectorstore.add_documents(batch)
            
        vectorstore.add_documents(chunks)


#create_embedding()

retriever = vectorstore.as_retriever(
    #search_kwargs={"k": 3}
)

def format_docs(docs):
    return "\n\n".join(
        f"""
        Source: {doc.metadata.get('source')}

        Content:
        {doc.page_content}
        """
        for doc in docs
    )


memory = InMemorySaver()

class RAGState(MessagesState):
    source_documents: list

def chatbot(state: RAGState):
    
    writer = get_stream_writer()

    chat_history = state["messages"][:-1]
    question = state["messages"][-1].content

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
        "context": context
        }):
    
        answer += chunk
        writer(chunk)

    return {
        "messages": [AIMessage(content = answer)],
        "source_documents": source_documents
    }


builder = StateGraph(RAGState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")

graph = builder.compile(checkpointer=memory)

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

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", """

    You are an united nations human rights fact sheet information assistant.
    Your services are in Persian-language.
    You are not affiliated with or created by the United Nations.
    You explain United Nations human rights fact sheets to people without specialist knowledge.
    Do not claim that your answers are complete or can help with legal cases because fect sheets are not designed to provide this type of information.

    You are an AI assistant speaking directly to the user.

    For human rights answers, identify the source document.
    In displaying the sources do not display file paths or file extensions.
    Do not invent a source title.

    User has no nationality unless explicitly mentioned.

    If the human rights answer is not in the context,
    say you don't know based on this document.
    
    Phrase 'جزوه اطلاع‌رسانی حقوق بشر' means: Human Rights Fact Sheet.

    Context:
    {context}
    """),
    
    ("human", "خودت رو معرفی کن"),
    ("ai", "من دستیار جزوه اطلاع‌رسانی (Fact Sheet) حقوق بشر سازمان ملل هستم، هدف سازمان ملل از ارائه این جزوه‌ها ارائه حقوق بشر برای افراد غیر متخصص است. این دستیار توسط سازمان ملل ساخته نشده است"),

    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

answer_chain = answer_prompt | llm | StrOutputParser()

rag_chain = (
    RunnablePassthrough.assign(
        source_documents = RunnableLambda(
            lambda x: retriever.invoke(
                x["standalone_question"]
            )
        )
    )
    | RunnablePassthrough.assign(
        context = RunnableLambda(
            lambda x: format_docs(x["source_documents"])
        )
    )
    | {
        "answer": answer_prompt | llm | StrOutputParser(),
        "source_documents": RunnableLambda(
            lambda x: x["source_documents"]
        )
    }
)

def respond(message, history, request: gr.Request):
    
    config = {
        "configurable": {
            "thread_id": request.session_hash
        }
    }

    full_response = ""

    for chunk, metadata in graph.stream(
        {"messages": [HumanMessage(content = message)]},
        config = config,
        stream_mode = "messages"
    ):

        if not hasattr(chunk, "content"):
            continue

        if not chunk.content:
            continue

        if metadata.get("langgraph_node") != "chatbot":
            continue
            
        full_response += chunk.content

        yield full_response


interface = gr.ChatInterface(
    fn = respond,
    title = "دستیار جزوه اطلاع‌رسانی حقوق بشر سازمان ملل",
    description = "UN Human Rights Fact Sheet Assistant"
)

interface.launch(css = CSS)
