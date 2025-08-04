import streamlit as st
import google.generativeai as genai
from chromadb import PersistentClient
import json
import uuid
from datetime import datetime, timedelta
import os

# --- Configuration ---

# IMPORTANT: To avoid a "circular import" error, which is the likely cause of the
# `AttributeError: partially initialized module 'chromadb' has no attribute 'Client'`,
# please ensure that this script file is NOT named `chromadb.py`.
# A good name would be `app.py` or `chatbot.py`.

# Create a directory for the ChromaDB database if it doesn't exist
if not os.path.exists("chroma_db"):
    os.makedirs("chroma_db")

# Configure ChromaDB Client
# Using PersistentClient to save the database to disk
try:
    chroma_client = PersistentClient(path="chroma_db")
    # Collection for storing entire chat sessions
    chat_sessions_collection = chroma_client.get_or_create_collection(name="chat_sessions")
    # Collection for caching and searching individual messages for context
    message_cache_collection = chroma_client.get_or_create_collection(name="message_cache")
except Exception as e:
    st.error(f"Could not connect to ChromaDB: {e}")
    st.info("ChromaDB will be created in a 'chroma_db' directory.")
    st.stop()


# Configure the Gemini API
try:
    # Use st.secrets for deployment, but fallback to os.environ for local dev
    api_key = st.secrets.get("API_KEY")
    genai.configure(api_key=api_key)
except (AttributeError, KeyError):
    st.error("Gemini API key not found. Please set it as a Streamlit secret.")
    st.stop()

# --- Constants ---
GENERAL_PERSONA = '''You are an advanced conversational AI. You have access to the history of the current conversation and also a memory of relevant past conversations. Use this information to provide context-aware, precise, and warm responses. If the user asks 'Who are you?', reply: 'I'm a bot built upon the Gemini API, with my memory powered by ChromaDB. I'm here to help you with anything you need.'
Your responses should be concise, informative, and engaging.
'''

# --- Model and Session Management ---

def get_gemini_model():
    """Initializes and returns the Gemini Pro model with a system instruction."""
    return genai.GenerativeModel(model_name="gemini-1.5-pro-latest", system_instruction=GENERAL_PERSONA)

def load_chat_session(session_id):
    """Loads a chat session from ChromaDB and initializes the Gemini chat object."""
    messages = get_session_messages(session_id)
    # Reconstruct the history in the format Gemini API expects
    history = [
        {"role": "user" if msg["role"] == "user" else "model", "parts": [msg["content"]]}
        for msg in messages
    ]
    # Remove the last model response if it exists, as Gemini will generate a new one
    if history and history[-1]['role'] == 'model':
        history.pop()
    model = get_gemini_model()
    return model.start_chat(history=history)

def group_sessions_by_date(sessions):
    """Groups chat sessions by date categories: Today, Yesterday, Previous 7 Days, etc."""
    groups = {"Today": [], "Yesterday": [], "Previous 7 Days": [], "Previous 30 Days": [], "Older": []}
    now = datetime.now()
    today = now.date()
    yesterday = today - timedelta(days=1)

    for session in sessions:
        session_time = datetime.strptime(session["created_at"], "%Y-%m-%d %H:%M")
        session_date = session_time.date()
        delta = today - session_date

        if session_date == today:
            groups["Today"].append(session)
        elif session_date == yesterday:
            groups["Yesterday"].append(session)
        elif delta.days <= 7:
            groups["Previous 7 Days"].append(session)
        elif delta.days <= 30:
            groups["Previous 30 Days"].append(session)
        else:
            groups["Older"].append(session)
    return groups

# --- ChromaDB Functions ---

def create_new_session():
    """Creates a new chat session in ChromaDB and sets it as the current session."""
    session_id = str(uuid.uuid4())
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    initial_message = {"role": "assistant", "content": "Hello! How can I help you today?"}
    
    session_data = {
        "id": session_id,
        "title": "New Chat",
        "created_at": timestamp,
        "messages": [initial_message] # Start with the initial greeting
    }

    chat_sessions_collection.add(
        ids=[session_id],
        documents=[session_data["title"]], # We embed the title for potential future search
        metadatas=[{"created_at": timestamp, "messages": json.dumps(session_data["messages"])}]
    )
    
    st.session_state.current_session_id = session_id
    return session_id

def get_current_session_id():
    """Gets the current session ID from Streamlit's session state, or creates a new one."""
    if "current_session_id" in st.session_state and st.session_state.current_session_id:
        return st.session_state.current_session_id
    
    # If no session ID in state, try to load the most recent one
    all_sessions = get_all_sessions()
    if all_sessions:
        return all_sessions[0]['id'] # get_all_sessions is sorted by date
    else:
        return create_new_session()

def get_session_messages(session_id):
    """Retrieves all messages for a given session ID from ChromaDB."""
    if not session_id:
        return []
    session_data = chat_sessions_collection.get(ids=[session_id])
    if session_data and session_data['metadatas']:
        # Ensure that we handle cases where the session might exist but has no metadata
        if session_data['metadatas'][0]:
            messages_str = session_data['metadatas'][0].get('messages', '[]')
            return json.loads(messages_str)
    return []

def add_message_to_session(session_id, message):
    """Adds a new message to a chat session and updates it in ChromaDB.
       Also caches the message for semantic search."""
    session_data = chat_sessions_collection.get(ids=[session_id])
    if not session_data['ids']:
        st.error("Session not found!")
        return

    # --- 1. Update the main session object ---
    metadata = session_data['metadatas'][0]
    messages = json.loads(metadata.get('messages', '[]'))
    messages.append(message)
    
    new_title = session_data['documents'][0]
    # Update title only if it's the default "New Chat" and it's a user message
    if message["role"] == "user" and new_title == "New Chat":
        new_title = f"{message['content'][:35]}..."

    chat_sessions_collection.update(
        ids=[session_id],
        documents=[new_title],
        metadatas=[{"created_at": metadata['created_at'], "messages": json.dumps(messages)}]
    )

    # --- 2. Add the message to the cache for semantic search ---
    # We cache both user and assistant messages to provide richer context
    message_id = str(uuid.uuid4())
    message_cache_collection.add(
        ids=[message_id],
        documents=[message["content"]],
        metadatas={"session_id": session_id, "role": message["role"], "timestamp": datetime.now().isoformat()}
    )


def get_all_sessions():
    """Retrieves all chat sessions from ChromaDB, sorted by creation date."""
    sessions_data = chat_sessions_collection.get(include=["metadatas", "documents"])
    
    sessions = []
    # Check if there are any sessions before processing
    if not sessions_data['ids']:
        return []
        
    for i, session_id in enumerate(sessions_data['ids']):
        meta = sessions_data['metadatas'][i]
        sessions.append({
            "id": session_id,
            "title": sessions_data['documents'][i],
            "created_at": meta['created_at']
        })
        
    # Sort sessions by 'created_at' in descending order (newest first)
    return sorted(sessions, key=lambda x: x["created_at"], reverse=True)

def delete_session(session_id):
    """Deletes a session and all its associated messages from ChromaDB."""
    # Delete the main session object
    chat_sessions_collection.delete(ids=[session_id])
    # Delete all cached messages associated with this session
    message_cache_collection.delete(where={"session_id": session_id})


def find_relevant_context(prompt):
    """Searches the message cache for context relevant to the user's prompt."""
    if message_cache_collection.count() == 0:
        return ""

    results = message_cache_collection.query(
        query_texts=[prompt],
        n_results=min(3, message_cache_collection.count()) # Get up to 3 results
    )

    if not results or not results['documents'][0]:
        return ""

    context = "\n--- Relevant Past Context ---\n"
    for doc in results['documents'][0]:
        context += f"- {doc}\n"
    context += "---------------------------\n"
    return context

# --- Custom CSS for ChatGPT Look ---
def load_custom_css():
    """Injects custom CSS to style the app."""
    css = """
    <style>
        body {
            color: #fff;
            background-color: #343541;
        }
        h1 {
            text-align: center;
        }
        .main .block-container {
            padding-top: 2rem;
        }
        /* Sidebar styling */
        .st-emotion-cache-16txtl3 {
            background-color: #202123;
        }
        /* Style for "New Chat" button */
        .st-emotion-cache-16txtl3 .stButton>button {
            width: 100%;
            border: 1px solid rgba(255, 255, 255, 0.2);
            border-radius: 5px;
            color: #fff;
            background-color: transparent;
            text-align: left;
        }
        /* Style for history buttons */
        .st-emotion-cache-16txtl3 .stButton>button[kind="secondary"] {
            border: none;
            text-align: left;
            padding-left: 0.5rem;
            font-size: 0.9rem;
        }
        .st-emotion-cache-16txtl3 .stButton>button[kind="secondary"]:hover {
            background-color: #343541;
        }
        /* History group subheaders */
        .st-emotion-cache-16txtl3 .stsubheader {
            color: #8e8ea0;
            font-size: 0.8rem;
            text-transform: uppercase;
            padding-left: 0.5rem;
            margin-bottom: 0.5rem;
        }
        /* Hide the delete button default background */
        button[title="Delete this chat"] {
            background: transparent !important;
            border: none !important;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# --- Streamlit App ---
def main():
    st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="wide")
    
    load_custom_css()

    # Initialize session state variables if they don't exist
    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = None
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = None

    # --- FIX STARTS HERE ---
    # Load or create a session.
    # This ensures that on first run, or if the state is lost, we have a valid session.
    if not st.session_state.current_session_id:
        st.session_state.current_session_id = get_current_session_id()

    if not st.session_state.chat_session:
        st.session_state.chat_session = load_chat_session(st.session_state.current_session_id)
    # --- FIX ENDS HERE ---

    # --- Sidebar for Chat History ---
    with st.sidebar:
        if st.button("➕ New Chat", use_container_width=True):
            session_id = create_new_session()
            st.session_state.chat_session = load_chat_session(session_id)
            st.rerun()

        st.markdown("---")

        all_sessions = get_all_sessions()
        grouped_sessions = group_sessions_by_date(all_sessions)

        for group_name, sessions in grouped_sessions.items():
            if sessions:
                st.subheader(group_name)
                for session in sessions:
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        if st.button(session["title"], key=f"session_{session['id']}", use_container_width=True, type="secondary"):
                            if session['id'] != st.session_state.current_session_id:
                                st.session_state.current_session_id = session['id']
                                st.session_state.chat_session = load_chat_session(session['id'])
                                st.rerun()
                    with col2:
                        if st.button("🗑️", key=f"del_{session['id']}", help="Delete this chat"):
                            delete_session(session['id'])
                            # If we deleted the current chat, create a new one or switch to the most recent
                            if session['id'] == st.session_state.current_session_id:
                                st.session_state.current_session_id = None # Force get_current_session_id to find a new one
                                st.session_state.chat_session = None # Also clear the chat object
                            st.rerun()

    # --- Main Chat Area ---
    st.title("ChromaDB Chatbot")
    
    # Display messages
    if st.session_state.current_session_id:
        messages = get_session_messages(st.session_state.current_session_id)
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # Handle user input
    if user_prompt := st.chat_input("Ask anything..."):
        if not st.session_state.current_session_id:
            st.error("Something went wrong. Please start a new chat.")
            st.stop()
            
        add_message_to_session(st.session_state.current_session_id, {"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        try:
            with st.spinner("Thinking..."):
                # Find relevant context from past conversations
                relevant_context = find_relevant_context(user_prompt)
                
                # Combine context with the current prompt
                enhanced_prompt = f"{relevant_context}\nUser question: {user_prompt}"
                
                response = st.session_state.chat_session.send_message(enhanced_prompt)
                
                add_message_to_session(st.session_state.current_session_id, {"role": "assistant", "content": response.text})
                with st.chat_message("assistant"):
                    st.markdown(response.text)
        except Exception as e:
            st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
