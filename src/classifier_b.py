# src/classifier.py

from langchain_openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from typing import Dict
from config import (
    LLM_MODEL,
    OPENAI_API_KEY,
    SIMILARITY_THRESHOLD,
    NON_COMPLIANCE_MATRIX
)

# --- Initialize LLM ---
llm = ChatOpenAI(temperature=0, model_name=LLM_MODEL, openai_api_key=OPENAI_API_KEY)

# --- RAG Classifier ---
def classify_email_rag(email_text: str, db: FAISS) -> Dict:
    """Classifies an email using similarity search against the VectorDB."""
    if not db:
        return {"status": "error", "message": "VectorDB not available."}

    results = db.similarity_search_with_score(email_text, k=1)
    
    print(f"RAG Results: {results}") 
    
    filtered_results = [(doc, score) for doc, score in results if score < SIMILARITY_THRESHOLD]
    
    print(f"Filtered Results: {filtered_results}")


    if filtered_results:
        top_result, score = results[0]
        print(f"Top Result: {top_result.page_content}")
        print(f"Metadata: {top_result.metadata}")
        print(f"Score: {score}")    
        # FAISS returns L2 distance (lower is better). We simulate normalizing
        # it to a "confidence score" where higher is better.
        # This normalization is for demonstration; a robust solution would
        # analyze score distributions to find an optimal conversion.
        normalized_score = max(0, 1 - (score / 1000))
        print(f"Normalized Score: {normalized_score}")
        if normalized_score > SIMILARITY_THRESHOLD:
            category = top_result.metadata.get("category", "Uncategorized")
            compliance_info = NON_COMPLIANCE_MATRIX.get(category, {"compliant": "Review", "priority": "N/A"})
            return {
                "status": "success", "source": "RAG", "category": category,
                "score": normalized_score, "compliant": compliance_info["compliant"],
                "priority": compliance_info["priority"]
            }

    return {"status": "fallback", "message": "Confident classification not possible via RAG."}

# --- LLM Fallback Classifier ---

llm_prompt_template = """
    You are an expert email compliance analyst. Classify the email below into ONE of the following categories: {categories}.
    If it doesn't fit, classify as 'New Category' and suggest a short, descriptive name.

    Respond ONLY in this format:
    Category: [Chosen Category or 'New Category']
    Suggested Category: [Your suggestion if 'New Category', otherwise N/A]
    Description: [A brief description of why this category was chosen]

    Email:
    ---
    {email_text}
    ---
    """
prompt = PromptTemplate.from_template(llm_prompt_template)
    
llm_chain = LLMChain(llm=llm, prompt=prompt)


def classify_email_llm(email_text: str) -> Dict:
    """Classifies an email using the LLM fallback."""   

    categories = list(NON_COMPLIANCE_MATRIX.keys())
    sep = ","  # separator
    response = llm_chain.invoke({"email_text": email_text, "categories": sep.join(categories)})

    # Extract the output text from the response dict
    if isinstance(response, dict):
        # Try both common keys
        output = response.get("text") or response.get("output") or ""
    else:
        output = str(response)

   
    try:
        print(f"LLM Response: {output}")
        suggested_category="N/A"
        category = output.split("Category:")[1].split("\n")[0].strip()
        is_new = "New Category" in category
        if is_new:
            suggested_category = output.split("Suggested Category:")[1].strip()

        compliance_info = NON_COMPLIANCE_MATRIX.get(category, {"compliant": "Review", "priority": "N/A"})
        return {
            "status": "success", "source": "LLM", "category": category,"suggested_category": suggested_category if is_new else "N/A",
            "description": output.split("Description:")[1].strip(),
            "compliant": compliance_info["compliant"], "priority": compliance_info["priority"],
            "is_new": is_new
        }
    except IndexError:
        return {"status": "error", "message": "Could not parse LLM response.", "raw_response": output}


# --- Non-Compliance Details Extractor ---
details_prompt = PromptTemplate.from_template(
        "Analyze the email, classified as '{category}'. "
        "Extract the exact sentence(s) that justify this non-compliant classification. "
        "Quote directly from the email.\n\nEmail:\n---\n{email_text}\n---\nExtracted reason:"
    )

details_chain = LLMChain(llm=llm, prompt=details_prompt)


def get_non_compliant_details(email_text: str, category: str) -> str:
    """Extracts the specific text snippet that indicates non-compliance."""
    
    reason = details_chain.invoke({"email_text": email_text, "category": category})
    print(f"Non-compliance Reason: {reason} type: {type(reason)}")
    if isinstance(reason, dict):
        reason = reason.get("text", "")
    elif not isinstance(reason, str):
        reason = str(reason)
    return reason.strip()

# --- Master Classification Function ---
def classify_email(email_text: str, db: FAISS) -> Dict:
    """Orchestrates the full classification pipeline (RAG -> LLM -> Details)."""
    result = classify_email_rag(email_text, db)
    print(f"RAG Classification Result: {result}")   

    if result.get("status") == "fallback":
        result = classify_email_llm(email_text)

    if result.get("status") == "success" and result.get("compliant") == "Non-Compliant":
        result["non_compliance_reason"] = get_non_compliant_details(email_text, result["category"])

    return result