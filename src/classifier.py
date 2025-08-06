# src/classifier.py

from langchain_openai import OpenAI
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from typing import Dict, List
from config import (
    LLM_MODEL,
    OPENAI_API_KEY,
    SIMILARITY_THRESHOLD,
    NON_COMPLIANCE_MATRIX
)

# --- Initialize LLM ---
llm = ChatOpenAI(temperature=0, model_name=LLM_MODEL, openai_api_key=OPENAI_API_KEY)


# --- STEP 1: High-Confidence RAG Classifier ---
def classify_email_rag(email_text: str, db: FAISS) -> Dict:
    """
    Attempts to classify an email with high confidence using a direct
    similarity search against the VectorDB.
    """
    if not db:
        return {"status": "error", "message": "VectorDB not available."}

    # Find the single most similar document
    results = db.similarity_search_with_score(email_text, k=1)

    print(f"RAG Results: {results}") 
    
    filtered_results = [(doc, score) for doc, score in results if score < SIMILARITY_THRESHOLD]
    
    print(f"Filtered Results: {filtered_results}")

    if filtered_results:
        top_result, score = results[0]
        print(f"Top Result: {top_result.page_content}")
        print(f"Metadata: {top_result.metadata}")
        print(f"Score: {score}")    
        # Normalize score (lower L2 distance is better, so we invert it for confidence)
        normalized_score = max(0, 1 - (score / 1000))

        if normalized_score > SIMILARITY_THRESHOLD:
            category = top_result.metadata.get("category", "Uncategorized")
            compliance_info = NON_COMPLIANCE_MATRIX.get(category, {"compliant": "Review", "priority": "N/A"})
            return {
                "status": "success", "source": "RAG (High Confidence)", "category": category,
                "score": normalized_score, "compliant": compliance_info["compliant"],
                "priority": compliance_info["priority"]
            }

    # If confidence is too low, signal to proceed to the next step
    return {"status": "continue", "message": "Low confidence RAG score. Proceeding to contextual LLM."}


# --- STEP 2: Contextual LLM Classifier (NEW) ---
contextual_llm_prompt_template = """
You are an expert email compliance analyst. Your task is to classify an incoming email based on the provided context of existing, similar emails from our knowledge base.

Here are some existing examples that might be relevant:
--- CONTEXT START ---
{context}
--- CONTEXT END ---

Here is the list of all possible categories: {categories}

Now, analyze the following new email and classify it into ONE of the categories listed above. Base your decision on the context provided. If none of the existing categories are a good fit, even with the context, classify it as 'New Category'.

--- NEW EMAIL TO CLASSIFY ---
{email_text}
---

Respond ONLY in this format:
Category: [Chosen Category or 'New Category']
"""
contextual_llm_chain = LLMChain(llm=llm, prompt=PromptTemplate.from_template(contextual_llm_prompt_template))

def classify_with_contextual_llm(email_text: str, db: FAISS) -> Dict:
    """
    Performs a similarity search to find context, then asks the LLM to classify
    the email based on that context.
    """
    # Retrieve top 3 most similar documents to use as context
    context_docs = db.similarity_search(email_text, k=5)
    print(f"Context Documents: {context_docs}")
    if not context_docs:
        # If no context is found, we must fall back
        return {"status": "fallback", "message": "No relevant context found in VectorDB."}

    # Format the context for the prompt
    context_str = "\n---\n".join(
        f"Category: {doc.metadata.get('category', 'N/A')}\nContent: {doc.page_content}"
        for doc in context_docs
    )

    print(f"Context for LLM: {context_str}")

    categories = list(NON_COMPLIANCE_MATRIX.keys())    
    sep= ","  # separator  
    response=contextual_llm_chain.invoke({"email_text":email_text,"context": contextual_llm_chain, "categories": sep.join(categories)})
    print(f"Contextual LLM Response: {response}")
    # Extract the output text from the response dict
    if isinstance(response, dict):
        # Try both common keys
        response = response.get("text") or response.get("output") or ""
    else:
        response = str(response)
    print(f"Raw Response: {response}")
    try:
        category = response.split("Category:")[1].strip()
        print(f"Extracted Category: {category}")
        if not category or "New Category" in category:
            return {"status": "fallback", "message": "Contextual LLM suggested a new category."}

        compliance_info = NON_COMPLIANCE_MATRIX.get(category, {"compliant": "Review", "priority": "N/A"})
        print(f"Compliance Info: {compliance_info}")    
        return {
            "status": "success", "source": "LLM (With Context)", "category": category,
            "compliant": compliance_info["compliant"], "priority": compliance_info["priority"]
        }
    except IndexError:
        return {"status": "fallback", "message": "Could not parse contextual LLM response."}


# --- STEP 3: Final LLM Fallback Classifier ---
fallback_llm_prompt_template = """
You are an expert email compliance analyst. All previous attempts to classify the following email with existing knowledge have failed.
Your task is to classify it into ONE of the following predefined categories: {categories}.
If the email absolutely does not fit into any of the above, classify it as 'New Category' and YOU MUST suggest a concise, one-to-three-word name for this new category.

Respond ONLY in this format:
Category: [Chosen Category or 'New Category']
Suggested Category: [Your suggestion if 'New Category', otherwise N/A]

Email to analyze:
---
{email_text}
---
"""
fallback_llm_chain = LLMChain(llm=llm, prompt=PromptTemplate.from_template(fallback_llm_prompt_template))

def classify_email_llm_fallback(email_text: str) -> Dict:
    """Classifies an email using the LLM as a last resort."""
    categories = list(NON_COMPLIANCE_MATRIX.keys())
    sep= ","  # separator  
    response = fallback_llm_chain.invoke({"email_text":email_text, "categories": sep.join(categories)})
    print(f"LLM Fallback Response: {response}")
     # Extract the output text from the response dict
    if isinstance(response, dict):
        # Try both common keys
        response = response.get("text") or response.get("output") or ""
    else:
        response = str(response)

    try:
        category = response.split("Category:")[1].split("\n")[0].strip()
        is_new = "New Category" in category
        if is_new:
            category = response.split("Suggested Category:")[1].strip()

        compliance_info = NON_COMPLIANCE_MATRIX.get(category, {"compliant": "Review", "priority": "N/A"})
        return {
            "status": "success", "source": "LLM (Fallback)", "category": category,
            "compliant": compliance_info["compliant"], "priority": compliance_info["priority"],
            "is_new": is_new
        }
    except IndexError:
        return {"status": "error", "message": "Could not parse LLM fallback response.", "raw_response": response}


# --- Non-Compliance Details Extractor (No changes) ---
details_prompt = PromptTemplate.from_template(
    "Analyze the email, classified as '{category}'. "
    "Extract the exact sentence(s) that justify this non-compliant classification. "
    "Quote directly from the email.\n\nEmail:\n---\n{email_text}\n---\nExtracted reason:"
)
details_chain = LLMChain(llm=llm, prompt=details_prompt)

def get_non_compliant_details(email_text: str, category: str) -> str:
    """Extracts the specific text snippet that indicates non-compliance."""
    reason = details_chain.invoke({"email_text":email_text, "category":category})
    if isinstance(reason, dict):
        reason = reason.get("text", "")
    elif not isinstance(reason, str):
        reason = str(reason)
    return reason.strip()


# --- Master Classification Orchestrator (UPDATED) ---
def classify_email(email_text: str, db: FAISS) -> Dict:
    """
    Orchestrates the full classification pipeline:
    1. High-Confidence RAG -> 2. Contextual LLM -> 3. Fallback LLM -> 4. Details Extraction
    """
    # Step 1: Try for a high-confidence direct match
    result = classify_email_rag(email_text, db)
    if result.get("status") == "success":
        pass  # Classification complete

    # Step 2: If not found, try the contextual LLM search
    elif result.get("status") == "continue":
        result = classify_with_contextual_llm(email_text, db)
        if result.get("status") == "success":
            pass # Classification complete
    
    # Step 3: If all else fails, use the final LLM fallback
    if result.get("status") != "success":
        result = classify_email_llm_fallback(email_text)

    # Step 4: If the final result is non-compliant, extract the reason
    if result.get("status") == "success" and result.get("compliant") == "Non-Compliant":
        result["non_compliance_reason"] = get_non_compliant_details(email_text, result["category"])

    return result