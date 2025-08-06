# src/data_loader.py

import json
from langchain.docstore.document import Document
from typing import List

def load_initial_data(json_file_path: str) -> List[Document]:
    """
    Loads emails from a specified JSON file and converts them into
    a list of LangChain Document objects.

    Args:
        json_file_path: The path to the input JSON file.

    Returns:
        A list of Document objects.
    """
    docs = []
    try:
        with open(json_file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {json_file_path} was not found.")
        return []
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from the file {json_file_path}.")
        return []

    for item in data:
        text = item.get("Text")
        metadata_raw = item.get("Metadata", {})

        if not text:
            continue  # Skip entries without text content

        # Ensure metadata is a dictionary
        if isinstance(metadata_raw, str):
            try:
                metadata = json.loads(metadata_raw)
            except json.JSONDecodeError:
                print(f"Warning: Could not parse metadata string for an email. Using default.")
                metadata = {"Category": "Uncategorized"}
        else:
            metadata = metadata_raw

        docs.append(Document(
            page_content=text,
            metadata={
                "category": metadata.get("Category", "Uncategorized"),
                "Classification": metadata.get("Classification", "N/A"),
                "id": item.get("id", "N/A")
            }
        ))
    print(f"Successfully loaded {len(docs)} documents from {json_file_path}.")
    return docs