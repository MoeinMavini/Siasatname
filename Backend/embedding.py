from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings

from pathlib import Path

import json
import os
import re

BASE_DIR = Path(__file__).resolve().parent

def make_page_documents(text_path):
    """
    Cut source text to page sized documents
    """

    with open(BASE_DIR / "Resource" / "Source" / "Siasatnameh_Meta.json",
              "r", 
              encoding="utf-8") as f:
        chapters = json.load(f)["Chapters"]

    text = Path(text_path).read_text(encoding="utf-8")
    
    documents = []
    page = None
    current_chapter = []
    chapter_count = 0
    current_text = []

    def save_page():
        # To skip first call as pages are marked at the beginning
        if page is not None:
            content = "\n".join(current_text).strip()

            if content:
                metadata = {
                    "Page": page,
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
                    current_chapter.append(chapters[chapter_count]["Name"])

                    if chapters[chapter_count]['Page_List'][
                        len(chapters[chapter_count]['Page_List']) - 1] == page:
                        chapter_count += 1

            else:
                # Some small chapters are in the same page and many are multiple pages long
                if chapters[chapter_count]['Last_Page'] == int(page):
                    while chapters[chapter_count]['Last_Page'] == int(page):
                        current_chapter.append(chapters[chapter_count]["Name"])

                        if int(page) == 252:
                            break

                        chapter_count += 1
                        

                if chapters[chapter_count]['First_Page'] <= int(page):
                    current_chapter.append(chapters[chapter_count]["Name"])

            save_page()

            current_chapter = []
            current_text = []

        elif page is not None:
            current_text.append(line)

    return documents


if input("Confirm new embedding request (Type ok): ").strip().lower() == 'ok':
    print("Creating Vector Database")

    # The runtime locks the seed database as read-only; restore write
    # permission before regenerating it here.
    seed_vdb = BASE_DIR / "Resource" /" VDB"
    if seed_vdb.exists():
        for dirpath, dirnames, filenames in os.walk(seed_vdb):
            os.chmod(dirpath, 0o755)
            for name in filenames:
                os.chmod(Path(dirpath) / name, 0o644)

    embeddings = FastEmbedEmbeddings(
        model_name = "BAAI/bge-small-en-v1.5",
        cache_dir = BASE_DIR / "Resource" / "Embedding"
    )

    vectorstore = Chroma(
        embedding_function = embeddings,
        persist_directory = BASE_DIR / "Resource" / "VDB"
    )

    documents = make_page_documents(
        BASE_DIR / "Resource" / "Source" / "Siasatnameh.txt",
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