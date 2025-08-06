# src/config.py

import os
from dotenv import load_dotenv

# --- Load Environment Variables ---
# Create a .env file in the root of your project directory.
# Add your OpenAI API key to this file, e.g.: OPENAI_API_KEY="sk-..."
load_dotenv()


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --- Model and DB Configuration ---
VECTOR_DB_PATH = "faiss_email_vector_db"
EMBEDDING_MODEL = "text-embedding-3-large"
LLM_MODEL = "gpt-4"
INITIAL_DATA_PATH = "InitialEmailsetup.json"

# --- RAG Configuration ---
# This is a critical, tunable parameter. It represents the similarity score
# threshold for a classification to be considered confident.
# You will need to experiment with this value based on your data.
SIMILARITY_THRESHOLD = 0.85

# --- Non-Compliance & Prioritization Matrix ---
# This dictionary defines the compliance status and priority for each category.
# It is designed to be easily configurable and can be expanded.
NON_COMPLIANCE_MATRIX = {
    "Secrecy": {"compliant": "Non-Compliant", "priority": "High"},
    "Market Manipulation/Misconduct": {"compliant": "Non-Compliant", "priority": "Critical"},
    "Market Bribery": {"compliant": "Non-Compliant", "priority": "Critical"},
    "Change in communication": {"compliant": "Non-Compliant", "priority": "Medium"},
    "Complaints": {"compliant": "Compliant", "priority": "Low"},
    "Employee ethics": {"compliant": "Compliant", "priority": "Low"}    
}