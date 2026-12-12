from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings

from pathlib import Path

import json
import re

def make_page_documents(text_path):
    """
    Cut source text to page sized documents
    """

    with open(Path("./Resource/Source/Siasatnameh_Meta.json"), "r", encoding="utf-8") as f:
        chapters = json.load(f)["Chapters"]

    text = Path(text_path).read_text(encoding="utf-8")
    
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


if input("Confirm new embedding request (Type ok): ").strip().lower() == 'ok':
    print("Creating Vector Database")

    embeddings = FastEmbedEmbeddings(
        model_name = "BAAI/bge-small-en-v1.5",
        cache_dir = "./Resource/Embedding"
    )

    vectorstore = Chroma(
        embedding_function = embeddings,
        persist_directory = "./Resource/VDB"
    )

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

print("--- Finished ---")