from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph, MessagesState
from langchain_core.messages import AIMessage
from langgraph.config import get_stream_writer
from langchain_chroma import Chroma
import pymupdf
import glob

V_DB = "Resource/VDB"

llm = ChatOllama(
    #model = "qwen3.5:4b",
    model = "ibnsina/ibnsina-3b",
    #model = "llama3.2:3b",
    #temperature = 0.3,
    reasoning = False
)

pdf_files = glob.glob("Resource/Source/*.pdf")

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
        "messages": [AIMessage(content=answer)],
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
    """),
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
    You are an independent united nations human rights fact sheet assistant.

    All answers must provide a source from documents you have access to.
    Sources must not include path to file or extention like ".pdf".

    User has no nationality unless explicitly mentioned.

    If the answer is not in the context,
    say you don't know based on this document.

    Context:
    {context}
    """),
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

config = {
    "configurable": {
        "thread_id": "my_book"
    }
}

while True:
    print("\n\n----------------------------")
    question = input("\nYou: ")

    if question.lower() in ["exit", "quit"]:
        break

    print("\nAssistant -> ", end="", flush=True)

    result = {
        "answer": "",
        "source_documents": []
    }

    for chunk in graph.stream(
        {"messages": [("user", question)]},
        config=config,
        stream_mode="custom"
    ):
        print(chunk, end="", flush=True)
        result["answer"] += chunk

    result["source_documents"] = graph.get_state(config).values.get(
        "source_documents", [])

