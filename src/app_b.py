# src/app.py

import streamlit as st
import pandas as pd
from langchain.docstore.document import Document
import os

# Import project modules
from config import NON_COMPLIANCE_MATRIX, INITIAL_DATA_PATH
from data_loader import load_initial_data
from vector_db import load_vector_db, create_and_save_vector_db, add_to_vector_db
from classifier import classify_email

# --- Page and Session State Configuration ---
st.set_page_config(layout="wide", page_title="Email Compliance Classifier")

def initialize_session_state():
    """Initializes Streamlit session state variables if they don't exist."""
    if 'vector_db' not in st.session_state:
        db = load_vector_db()
        if not db:
            st.info("VectorDB not found. Creating a new one from initial data...")
            initial_docs = load_initial_data(INITIAL_DATA_PATH)
            if initial_docs:
                db = create_and_save_vector_db(initial_docs)
            else:
                st.error("Could not initialize VectorDB due to data loading issues.")
                db = None
        st.session_state.vector_db = db

    # Initialize other session state variables
    for key, default_value in [
        ('feedback_items', []),
        ('classification_results', []),
        ('compliance_matrix', NON_COMPLIANCE_MATRIX.copy())
    ]:
        if key not in st.session_state:
            st.session_state[key] = default_value

# --- UI Component: Classification ---
def ui_classification():
    st.header("Classify New Emails")
    # ... (rest of the classification UI code is the same)
    input_method = st.radio("Choose input method:", ("Single Email Text", "Upload CSV File"))

    if input_method == "Single Email Text":
        email_input = st.text_area("Paste the email text below:", height=250, placeholder="Enter email content here...")
        if st.button("Classify Email"):
            if email_input.strip() and st.session_state.vector_db:
                with st.spinner("🧠 Analyzing email..."):
                    result = classify_email(email_input, st.session_state.vector_db)
                    st.session_state.classification_results.insert(0, (email_input, result))
            else:
                st.warning("Please enter email text. Ensure VectorDB is loaded.")

    if input_method == "Upload CSV File":
        uploaded_file = st.file_uploader("CSV must have a 'Text' column", type="csv")
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                if 'Text' not in df.columns:
                    st.error("The uploaded CSV file must contain a 'Text' column.")
                elif st.button(f"Classify {len(df)} emails from CSV"):
                    results = []
                    progress_bar = st.progress(0, text="Classifying emails...")
                    for i, row in df.iterrows():
                        email_text = row['Text']
                        if pd.notna(email_text) and st.session_state.vector_db:
                            result = classify_email(str(email_text), st.session_state.vector_db)
                            results.append((email_text, result))
                        progress_bar.progress((i + 1) / len(df), text=f"Classifying email {i+1}/{len(df)}")
                    st.session_state.classification_results = results + st.session_state.classification_results
            except Exception as e:
                st.error(f"Failed to process CSV file: {e}")

    st.subheader("Classification Results")
    if not st.session_state.classification_results:
        st.info("No emails classified yet. Classify an email above to see results.")
    else:
        for i, (email, res) in enumerate(st.session_state.classification_results):
            color = "red" if res.get('compliant') == 'Non-Compliant' else "green" if res.get('compliant') == 'Compliant' else "orange"
            header = f"**Category: {res.get('category', 'N/A')}** | Status: :{color}[{res.get('compliant', 'N/A')}] | Priority: {res.get('priority', 'N/A')} | Source: {res.get('source', 'N/A')}"
            with st.expander(header, expanded=i==0):
                if res.get('compliant') == 'Non-Compliant':
                    st.error(f"**Reason:** {res.get('non_compliance_reason', 'Could not extract reason.')}")
                st.text_area("Original Email", email, height=150, key=f"email_{i}", disabled=True)
                if st.button("Send to Feedback", key=f"send_fb_{i}"):
                    st.session_state.feedback_items.append({"email": email, "result": res})
                    st.toast("Item sent for human review!")

# --- UI Component: Human Feedback ---
def ui_feedback():
    st.header("Human Feedback Dashboard")
    # ... (rest of the feedback UI code is the same)
    st.info("Review classifications and add new categories to improve the system.")

    if not st.session_state.feedback_items:
        st.success("The feedback queue is empty.")
    else:
        st.subheader(f"{len(st.session_state.feedback_items)} Items Awaiting Review")
        for i, item in enumerate(st.session_state.feedback_items):
            st.markdown("---")
            st.text_area("Email Text", item['email'], height=150, key=f"fb_email_{i}", disabled=True)
            st.write(f"**System's Proposed Category:** `{item['result']['category']}`")
            with st.form(f"feedback_form_{i}"):
                new_category = st.text_input("Confirm or Correct Category:", value=item['result']['category'])
                submitted = st.form_submit_button("✅ Approve and Add to Knowledge Base")
                if submitted and new_category.strip():
                    new_doc = Document(page_content=item['email'], metadata={'category': new_category})
                    updated_db = add_to_vector_db(st.session_state.vector_db, [new_doc])
                    if updated_db:
                        st.session_state.vector_db = updated_db
                        st.session_state.feedback_items.pop(i)
                        st.success(f"Feedback processed for category '{new_category}'.")
                        st.rerun()
                    else:
                        st.error("Failed to update the VectorDB.")

    st.subheader("Manually Add a New Category")
    with st.form("new_category_form"):
        st.write("Strictly define a new category with a clear example.")
        new_cat_name = st.text_input("New Category Name (Required)")
        example_email = st.text_area("Source Text Example (Required)", height=150)
        is_compliant = st.radio("Compliance Status", ("Compliant", "Non-Compliant"))
        priority = st.select_slider("Priority", ["Low", "Medium", "High", "Critical"])
        submitted = st.form_submit_button("Add New Category to System")
        if submitted:
            if new_cat_name and example_email and st.session_state.vector_db:
                new_doc = Document(page_content=example_email, metadata={'category': new_cat_name})
                updated_db = add_to_vector_db(st.session_state.vector_db, [new_doc])
                if updated_db:
                    st.session_state.vector_db = updated_db
                    st.session_state.compliance_matrix[new_cat_name] = {"compliant": is_compliant, "priority": priority}
                    st.success(f"Category '{new_cat_name}' added to the system!")
            else:
                st.error("All fields are required and the VectorDB must be loaded.")


# --- UI Component: View Vector DB (NEW) ---
def ui_view_db():
    """Renders a read-only view of the documents in the VectorDB."""
    st.header("🔎 Vector Database Explorer")

    if not st.session_state.vector_db:
        st.error("VectorDB is not loaded.")
        return

    try:
        # The docstore holds the original documents and is the most reliable way to view them.
        docstore = st.session_state.vector_db.docstore._dict
        if not docstore:
            st.info("The VectorDB is empty or the docstore is not accessible.")
            return

        st.info(f"Displaying **{len(docstore)}** documents from the knowledge base.")

        # Add a search bar to filter documents
        search_term = st.text_input("Search documents by content or category...").lower()

        filtered_docs = {
            doc_id: doc for doc_id, doc in docstore.items()
            if search_term in doc.page_content.lower() or
               search_term in doc.metadata.get("category", "").lower()
        }

        if not filtered_docs:
            st.warning("No documents match your search term.")
            return

        # Display documents in expanders
        for i, (doc_id, doc) in enumerate(filtered_docs.items()):
            category = doc.metadata.get("category", "N/A")
            with st.expander(f"**Category:** `{category}` (ID: {doc_id})"):
                st.markdown("**Content:**")
                st.text(doc.page_content)
                st.markdown("**Metadata:**")
                st.json(doc.metadata)

    except Exception as e:
        st.error(f"An error occurred while trying to display the VectorDB data: {e}")
        st.error("It's possible the internal structure of the FAISS object has changed. This feature may need an update.")

# --- Main App Router ---
def main():
    """Main function to run the Streamlit application."""
    st.title("📧 RAG-Powered Email Compliance Classifier")
    initialize_session_state()

    st.sidebar.title("Navigation")
    # Add the new "View Vector DB" option to the sidebar
    app_mode = st.sidebar.radio(
        "Choose a Mode",
        ["📧 Email Classification", "✍️ Human Feedback", "🔎 View Vector DB"]
    )

    if st.session_state.vector_db is None:
        st.error("CRITICAL ERROR: Vector Database could not be loaded. The application cannot function.")
        return

    # Routing logic
    if app_mode == "📧 Email Classification":
        ui_classification()
    elif app_mode == "✍️ Human Feedback":
        ui_feedback()
    elif app_mode == "🔎 View Vector DB":
        ui_view_db()

if __name__ == "__main__":
    main()