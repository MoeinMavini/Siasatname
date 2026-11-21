from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_chroma import Chroma
from tqdm import tqdm
from pathlib import Path
import glob
#TODO Deprications, Describe Sources Well, Pillow, Treaty or Conviction or What?
#TODO Priotize Easeier Answer
SOURCE = "Resource/Source/*.pdf"
V_DB = Path("Resource/VDB")

llm = ChatOllama(model = "llama3.2:3b",
                 temperature = 0.3
)

pdf_files = glob.glob(SOURCE)

documents = []

for pdf in pdf_files:
    loader = PyMuPDFLoader(pdf)
    documents.extend(loader.load())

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

if False: #input("Confirm new embedding request: (Type ok): ") == 'ok':

    # Embed in batches
    #batch_size = 32

    #for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
        #batch = chunks[i:i + batch_size]
        #vectorstore.add_documents(batch)
        
    vectorstore.add_documents(chunks)

# 1. Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# 2. Conversation history storage
store = {}

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# 3. Question contextualization prompt
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Rewrite the latest question into a standalone question
    using the conversation history.

    Do not answer the question.
    If it is already standalone, return it unchanged.
    """),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])


# 4. Contextualization chain
contextualize_chain = (
    contextualize_prompt
    | llm
    | StrOutputParser()
)


# 5. Answer generation prompt
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Answer the question using only the provided context.

    If the answer is not in the context,
    say you don't know based on this document.

    Context:
    {context}
    """),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])


# 6. Format retrieved documents
def format_docs(docs):
    return "\n\n".join(
        f"""
        Source: {doc.metadata.get('source')}
        Page: {doc.metadata.get('page', 'Unknown')}

        Content:
        {doc.page_content}
        """
        for doc in docs
    )


# 7. RAG chain
rag_chain = (
    RunnablePassthrough.assign(
        source_documents=RunnableLambda(
            lambda x: retriever.invoke(
                x["standalone_question"]
            )
        )
    )
    | RunnablePassthrough.assign(
        context=RunnableLambda(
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


# 8. Add question contextualization
preprocessing = RunnablePassthrough.assign(
    standalone_question=contextualize_chain
)

contextual_rag_chain = preprocessing | rag_chain


# 9. Add conversation history
conversational_chain = RunnableWithMessageHistory(
    contextual_rag_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="chat_history",
    output_messages_key="answer"
)


# 10. Start chatting
config = {
    "configurable": {
        "session_id": "my_book"
    }
}

while True:
    question = input("\nYou: ")

    if question.lower() in ["exit", "quit"]:
        break

    print("\nAssistant: ", end="", flush=True)

    result = {
        "answer": "",
        "source_documents": []
    }

    for chunk in conversational_chain.stream(
        {"question": question},
        config=config
    ):
        # Stream answer
        if "answer" in chunk:
            print(chunk["answer"], end="", flush=True)
            result["answer"] += chunk["answer"]

        # Collect source documents
        if "source_documents" in chunk:
            result["source_documents"] = chunk["source_documents"]

    print("\n\nSources:")

    pages = sorted(set(
        doc.metadata.get("page")
        for doc in result["source_documents"]
        if doc.metadata.get("page") is not None
    ))

    print("Pages:", pages)

"""
from PIL import Image, ImageDraw, ImageFont

# Create a blank image
img = Image.new("RGB", (800, 400), color="white")

# Create drawing object
draw = ImageDraw.Draw(img)

# Load a font
font = ImageFont.truetype(
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    35
)

# Write text
text = "I have the right to my own beliefs"

draw.text(
    (50, 150),
    text,
    fill="black",
    font=font
)

# Save image
img.save("my_image.png")

# Display image
img.show()
"""