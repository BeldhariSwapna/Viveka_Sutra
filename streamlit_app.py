import streamlit as st
import sqlite3
import hashlib
import secrets
import hmac
import io

from pathlib import Path
from threading import Lock
from datetime import datetime

from experiments.chat_with_mentor import WisdomMentorApplication


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="VivekaSutra AI — Grounded Wisdom Mentor",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "wisdom_mentor.db"

PBKDF2_ITERATIONS = 310000
request_lock = Lock()

LANGUAGE_OPTIONS = {
    "English (India)": "en-IN",
    "Telugu": "te-IN",
    "Hindi": "hi-IN",
}


# ==========================================================
# 2. DATABASE
# ==========================================================

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_pinned INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY(user_id)
                    REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );
        """)

        columns = [
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(conversations)"
            ).fetchall()
        ]
        if "is_pinned" not in columns:
            conn.execute("""
                ALTER TABLE conversations
                ADD COLUMN is_pinned INTEGER NOT NULL DEFAULT 0
            """)


initialize_database()


# ==========================================================
# 3. PASSWORD SECURITY AND AUTHENTICATION
# ==========================================================

def hash_password(password, salt=None):
    if salt is None:
        salt = secrets.token_hex(16)

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PBKDF2_ITERATIONS,
    ).hex()

    return password_hash, salt


def verify_password(password, stored_hash, salt):
    calculated_hash, _ = hash_password(password, salt)
    return hmac.compare_digest(calculated_hash, stored_hash)


def create_user(email, password):
    email = email.strip().lower()
    password_hash, salt = hash_password(password)

    try:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO users
                (email, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    email,
                    password_hash,
                    salt,
                    datetime.now().isoformat(),
                ),
            )
        return True, "Account created successfully."
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."


def authenticate_user(email, password):
    email = email.strip().lower()

    with get_connection() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,),
        ).fetchone()

    if user is None:
        return None

    if verify_password(password, user["password_hash"], user["salt"]):
        return {"id": user["id"], "email": user["email"]}

    return None


# ==========================================================
# 4. CONVERSATION AND MESSAGE OPERATIONS
# ==========================================================

def create_conversation(user_id, title):
    now = datetime.now().isoformat()

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO conversations
            (user_id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, title, now, now),
        )
        return cursor.lastrowid


def get_conversations(user_id):
    with get_connection() as conn:
        # Remove empty conversations left by an interrupted first turn.
        conn.execute(
            """
            DELETE FROM conversations
            WHERE user_id = ?
            AND NOT EXISTS (
                SELECT 1 FROM messages
                WHERE messages.conversation_id = conversations.id
            )
            """,
            (user_id,),
        )

        return conn.execute(
            """
            SELECT *
            FROM conversations
            WHERE user_id = ?
            AND EXISTS (
                SELECT 1 FROM messages
                WHERE messages.conversation_id = conversations.id
            )
            ORDER BY is_pinned DESC, updated_at DESC
            """,
            (user_id,),
        ).fetchall()


def get_messages(conversation_id):
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT id, role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()


def get_messages_before(conversation_id, message_id):
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT id, role, content
            FROM messages
            WHERE conversation_id = ? AND id < ?
            ORDER BY id ASC
            """,
            (conversation_id, message_id),
        ).fetchall()


def save_message(conversation_id, role, content):
    now = datetime.now().isoformat()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO messages
            (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, role, content, now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )


def update_message_and_remove_following(
    conversation_id, message_id, user_id, new_content
):
    now = datetime.now().isoformat()

    with get_connection() as conn:
        selected = conn.execute(
            """
            SELECT messages.id
            FROM messages
            JOIN conversations
              ON messages.conversation_id = conversations.id
            WHERE messages.id = ?
              AND messages.conversation_id = ?
              AND messages.role = 'user'
              AND conversations.user_id = ?
            """,
            (message_id, conversation_id, user_id),
        ).fetchone()

        if selected is None:
            return False

        conn.execute(
            """
            UPDATE messages SET content = ?
            WHERE id = ? AND conversation_id = ?
            """,
            (new_content, message_id, conversation_id),
        )
        conn.execute(
            """
            DELETE FROM messages
            WHERE conversation_id = ? AND id > ?
            """,
            (conversation_id, message_id),
        )
        conn.execute(
            """
            UPDATE conversations SET updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (now, conversation_id, user_id),
        )

    return True


def update_conversation_title(conversation_id, title, user_id):
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE conversations SET title = ?
            WHERE id = ? AND user_id = ?
            """,
            (title, conversation_id, user_id),
        )


def delete_conversation(conversation_id, user_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )


def set_conversation_pin(conversation_id, user_id, is_pinned):
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE conversations SET is_pinned = ?
            WHERE id = ? AND user_id = ?
            """,
            (int(is_pinned), conversation_id, user_id),
        )


def get_owned_conversation(conversation_id, user_id):
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT id, title
            FROM conversations
            WHERE id = ? AND user_id = ?
            """,
            (conversation_id, user_id),
        ).fetchone()


# ==========================================================
# 5. MENTOR INITIALIZATION AND RESPONSE
# ==========================================================

@st.cache_resource(show_spinner=False)
def load_mentor():
    print("Initializing Wisdom Mentor...", flush=True)
    return WisdomMentorApplication()


def generate_mentor_response(history_rows, user_query):
    mentor = load_mentor()

    history = [
        {"role": message["role"], "content": message["content"]}
        for message in history_rows
    ]

    with request_lock:
        previous_history = mentor.conversation_history
        mentor.conversation_history = history
        try:
            response = mentor.respond(user_query)
        finally:
            mentor.conversation_history = previous_history

    return response


# ==========================================================
# 6. VOICE TRANSCRIPTION
# ==========================================================

def transcribe_voice(audio_bytes, language_code):
    """Transcribe the WAV audio returned by Streamlit chat_input."""

    try:
        import speech_recognition as sr
    except ImportError as error:
        raise RuntimeError(
            "SpeechRecognition is not installed. Run: "
            "pip install SpeechRecognition"
        ) from error

    recognizer = sr.Recognizer()

    try:
        with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)

        transcript = recognizer.recognize_google(
            audio_data,
            language=language_code,
        )
        return transcript.strip()

    except sr.UnknownValueError as error:
        raise ValueError(
            "I could not understand the audio. Please record again "
            "and speak clearly."
        ) from error
    except sr.RequestError as error:
        raise RuntimeError(
            "Speech recognition service is unavailable. "
            "Please check your internet connection."
        ) from error
    except Exception as error:
        raise RuntimeError(
            f"Audio transcription failed: {type(error).__name__}: {error}"
        ) from error


# ==========================================================
# 7. SESSION STATE
# ==========================================================

DEFAULTS = {
    "user": None,
    "active_conversation": None,
    "rename_conversation_id": None,
    "delete_conversation_id": None,
    "edit_message_id": None,
    "edit_form_version": 0,
    "last_processed_audio_hash": None,
    "pending_voice_transcript": None,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# 8. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}

/* Page background - Pristine Slate Canvas */
.stApp {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
}

header[data-testid="stHeader"] {
    background-color: #F8FAFC !important;
    border-bottom: 1px solid #E2E8F0;
}

/* Professional Modern Dark Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0F172A !important;
    border-right: 1px solid #1E293B !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {
    color: #94A3B8 !important;
}

section[data-testid="stSidebar"] h3 {
    font-size: 11px !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
    color: #64748B !important;
    margin-top: 20px !important;
    margin-bottom: 8px !important;
}

section[data-testid="stSidebar"] hr {
    border-color: #1E293B !important;
    margin: 16px 0 !important;
}

/* Primary "New Chat" and Action Buttons in Sidebar */
section[data-testid="stSidebar"] button {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    padding: 8px 14px !important;
    transition: all 0.15s ease-in-out !important;
}

section[data-testid="stSidebar"] button:hover {
    background-color: #2563EB !important;
    border-color: #2563EB !important;
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] button p,
section[data-testid="stSidebar"] button span {
    color: inherit !important;
}

/* Top App Bar & Badges */
.corpus-badge {
    background-color: #EFF6FF;
    color: #1D4ED8 !important;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    border: 1px solid #DBEAFE;
    display: inline-block;
    vertical-align: middle;
    margin-left: 8px;
}

.subtitle {
    color: #64748B !important;
    font-size: 13.5px;
    margin-top: 2px;
}

/* Chat Canvas & Messages */
div[data-testid="stChatMessage"] {
    padding: 16px 20px !important;
    border-radius: 12px !important;
    margin-bottom: 14px !important;
    font-size: 14.5px !important;
    line-height: 1.65 !important;
}

/* User Bubble - Clean, subtle slate pill */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background-color: #F1F5F9 !important;
    border: 1px solid #E2E8F0 !important;
}

/* Assistant Bubble - Crisp card with subtle shadow and border */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05) !important;
}

div[data-testid="stChatMessage"] p,
div[data-testid="stChatMessage"] li {
    color: #1E293B !important;
    font-size: 14.5px !important;
}

div[data-testid="stChatMessage"] strong {
    color: #0F172A !important;
    font-weight: 600 !important;
}

/* Chat Input Bar - Sleek, centered enterprise search feel */
div[data-testid="stChatInput"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 12px -2px rgba(0, 0, 0, 0.05) !important;
    transition: all 0.2s ease;
}

div[data-testid="stChatInput"]:focus-within {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
}

/* Welcome Hero Card */
.hero-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 32px 28px;
    text-align: center;
    box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    margin-bottom: 24px;
}

.welcome-title {
    color: #0F172A !important;
    font-size: 24px !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px;
    margin-bottom: 8px;
}

.welcome-subtitle {
    color: #64748B !important;
    font-size: 14px !important;
    max-width: 540px;
    margin: 0 auto 18px auto;
    line-height: 1.5;
}

.prompt-grid {
    display: flex;
    gap: 8px;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 16px;
}

.prompt-pill {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 13px;
    color: #475569;
    font-weight: 500;
}

/* Primary UI Buttons */
.stButton button, .stFormSubmitButton button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #2563EB !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    padding: 7px 16px !important;
    transition: all 0.15s ease !important;
}

.stButton button:hover, .stFormSubmitButton button:hover {
    background-color: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
}

div[data-testid="stChatMessage"] button {
    background: #FFFFFF !important;
    color: #64748B !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 6px !important;
    font-size: 12px !important;
    padding: 3px 8px !important;
}

div[data-testid="stChatMessage"] button:hover {
    background: #F1F5F9 !important;
    color: #0F172A !important;
}

/* Form Inputs */
.stTextInput input, .stTextArea textarea {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
}

.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.12) !important;
}

hr { border-color: #E2E8F0 !important; }

/* Production-level Auth Card Container */
.auth-container {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 36px 32px 32px 32px;
    box-shadow: 0 10px 30px -4px rgba(0, 0, 0, 0.06), 0 4px 6px -2px rgba(0, 0, 0, 0.02);
    margin-bottom: 24px;
}

.auth-header {
    text-align: center;
    margin-bottom: 28px;
}

.auth-brand-logo {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    background: #EFF6FF;
    border: 1px solid #DBEAFE;
    border-radius: 12px;
    margin-bottom: 12px;
}

.auth-brand-logo svg {
    width: 22px;
    height: 22px;
    color: #2563EB;
}

.auth-title {
    font-size: 24px;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.4px;
    margin-bottom: 6px;
}

.auth-subtitle {
    font-size: 13.5px;
    color: #64748B;
    line-height: 1.5;
}

/* Polished Tab and Input Styling inside Form */
div[data-testid="stTabs"] button[role="tab"] {
    font-size: 13.5px !important;
    font-weight: 600 !important;
    padding: 10px 16px !important;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #2563EB !important;
    border-bottom: 2px solid #2563EB !important;
}

/* Clean Input Fields */
div[data-testid="stForm"] div[data-testid="stTextInput"] {
    margin-bottom: 14px !important;
}

div[data-testid="stForm"] label {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #334155 !important;
    margin-bottom: 4px !important;
}

div[data-testid="stForm"] input {
    height: 44px !important;
    border-radius: 8px !important;
    border: 1.5px solid #CBD5E1 !important;
    padding: 0 14px !important;
    font-size: 14px !important;
    transition: all 0.15s ease !important;
}

div[data-testid="stForm"] input:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
}

/* Primary Form Submit Button */
div[data-testid="stForm"] button[kind="primaryFormSubmit"],
div[data-testid="stForm"] button[type="submit"] {
    height: 44px !important;
    border-radius: 8px !important;
    font-size: 14.5px !important;
    font-weight: 600 !important;
    margin-top: 10px !important;
    background-color: #2563EB !important;
    border-color: #2563EB !important;
    color: #FFFFFF !important;
    box-shadow: 0 2px 4px rgba(37, 99, 235, 0.15) !important;
}

div[data-testid="stForm"] button[type="submit"]:hover {
    background-color: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
}


/* Focused Auth Card */
.auth-wrapper {
    max-width: 420px;
    margin: 0 auto;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 32px 30px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.01);
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 9. SIGN IN / SIGN UP
# ==========================================================

def authentication_page():
    st.markdown("<div style='height: 50px;'></div>", unsafe_allow_html=True)
    # Clean 3-column layout strictly proportioned for compact ~380px auth box
    _, center, _ = st.columns([1.8, 1.3, 1.8])

    with center:
        st.markdown(
            """
            <div class="auth-header">
                <div class="auth-brand-logo">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5"/>
                    </svg>
                </div>
                <div class="auth-title">VivekaSutra <span style="color:#2563EB;">AI</span></div>
                <div class="auth-subtitle">Grounded wisdom from timeless epics & scriptures.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        login_tab, signup_tab = st.tabs(["Sign In", "Create Account"])

        with login_tab:
            with st.form("login_form"):
                email = st.text_input(
                    "Email address",
                    placeholder="you@example.com",
                )
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button(
                    "Sign In",
                    use_container_width=True,
                )

                if submitted:
                    if not email or not password:
                        st.error("Please complete all fields.")
                    else:
                        user = authenticate_user(email, password)
                        if user:
                            st.session_state.user = user
                            st.session_state.active_conversation = None
                            st.session_state.edit_message_id = None
                            st.rerun()
                        else:
                            st.error("Incorrect email or password.")

        with signup_tab:
            with st.form("signup_form"):
                email = st.text_input(
                    "Email address",
                    placeholder="you@example.com",
                    key="signup_email",
                )
                password = st.text_input(
                    "Create password",
                    type="password",
                    key="signup_password",
                )
                confirm_password = st.text_input(
                    "Confirm password",
                    type="password",
                )
                submitted = st.form_submit_button(
                    "Create Account",
                    use_container_width=True,
                )

                if submitted:
                    if not email or not password or not confirm_password:
                        st.error("Please complete all fields.")
                    elif "@" not in email or "." not in email.split("@")[-1]:
                        st.error("Please enter a valid email address.")
                    elif len(password) < 8:
                        st.error("Password must contain at least 8 characters.")
                    elif password != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        success, message = create_user(email, password)
                        if success:
                            st.success("Account created! Please sign in.")
                        else:
                            st.error(message)


# ==========================================================
# 10. RENAME AND DELETE DIALOGS
# ==========================================================

@st.dialog("Rename conversation")
def rename_dialog(conversation_id, user_id):
    conversation = get_owned_conversation(conversation_id, user_id)
    if conversation is None:
        st.error("Conversation not found.")
        return

    with st.form("rename_conversation_form"):
        new_title = st.text_input(
            "Conversation name",
            value=conversation["title"],
        )
        save = st.form_submit_button(
            "Save changes",
            use_container_width=True,
        )

        if save:
            if not new_title.strip():
                st.error("Please enter a conversation name.")
            else:
                update_conversation_title(
                    conversation_id,
                    new_title.strip()[:100],
                    user_id,
                )
                st.session_state.rename_conversation_id = None
                st.rerun()


@st.dialog("Delete conversation")
def delete_dialog(conversation_id, user_id):
    conversation = get_owned_conversation(conversation_id, user_id)
    if conversation is None:
        st.error("Conversation not found.")
        return

    st.markdown("**Delete this conversation?**")
    st.write("This conversation and its messages will be permanently deleted.")

    cancel_col, delete_col = st.columns(2)

    with cancel_col:
        if st.button("Cancel", use_container_width=True):
            st.session_state.delete_conversation_id = None
            st.rerun()

    with delete_col:
        if st.button("Delete", type="primary", use_container_width=True):
            delete_conversation(conversation_id, user_id)

            if st.session_state.active_conversation == conversation_id:
                st.session_state.active_conversation = None
                st.session_state.edit_message_id = None

            st.session_state.delete_conversation_id = None
            st.rerun()


# ==========================================================
# 11. SIDEBAR
# ==========================================================

def render_sidebar(user):
    user_id = user["id"]

    with st.sidebar:
        st.markdown("<div style='text-align:center;font-size:26px;font-weight:700;color:#0F172A;letter-spacing:-0.5px;'>VivekaSutra <span style='color:#2563EB;'>AI</span></div>", unsafe_allow_html=True)
        st.caption("Grounded mentorship from timeless epics & scriptures.")
        st.divider()

        if st.button(":material/add: New Chat", use_container_width=True):
            st.session_state.active_conversation = None
            st.session_state.edit_message_id = None
            st.rerun()

        st.markdown("### Voice language")
        st.selectbox(
            "Choose the language you speak",
            options=list(LANGUAGE_OPTIONS.keys()),
            key="voice_language",
            label_visibility="collapsed",
        )
        st.caption("Used only when you record a voice message.")

        st.divider()
        st.markdown("### Your conversations")

        conversations = get_conversations(user_id)
        if not conversations:
            st.caption("Your conversations will appear here.")

        for conversation in conversations:
            conversation_id = conversation["id"]
            title = conversation["title"]
            is_pinned = bool(conversation["is_pinned"])

            title_col, menu_col = st.columns([0.82, 0.18])

            with title_col:
                display_title = ("📌 " if is_pinned else "") + title[:28]
                if st.button(
                    display_title,
                    key=f"open_{conversation_id}",
                    use_container_width=True,
                    help=title,
                ):
                    st.session_state.active_conversation = conversation_id
                    st.session_state.edit_message_id = None
                    st.rerun()

            with menu_col:
                with st.popover("⋮", use_container_width=True):
                    if is_pinned:
                        if st.button("Unpin", key=f"unpin_{conversation_id}"):
                            set_conversation_pin(conversation_id, user_id, False)
                            st.rerun()
                    else:
                        if st.button("Pin", key=f"pin_{conversation_id}"):
                            set_conversation_pin(conversation_id, user_id, True)
                            st.rerun()

                    st.divider()

                    if st.button("Rename", key=f"rename_{conversation_id}"):
                        st.session_state.rename_conversation_id = conversation_id
                        st.rerun()

                    if st.button("Delete", key=f"delete_{conversation_id}"):
                        st.session_state.delete_conversation_id = conversation_id
                        st.rerun()

        st.divider()
        st.caption(user["email"])

        if st.button(":material/logout: Sign Out", use_container_width=True):
            st.session_state.user = None
            st.session_state.active_conversation = None
            st.session_state.edit_message_id = None
            st.session_state.pending_voice_transcript = None
            st.rerun()


# ==========================================================
# 12. EDIT MESSAGE FORM
# ==========================================================

def render_edit_form(message, conversation_id, user_id):
    message_id = message["id"]
    version = st.session_state.edit_form_version
    form_key = f"edit_form_{message_id}_{version}"

    with st.form(form_key):
        edited_question = st.text_area(
            "Edit your question",
            value=message["content"],
            height=120,
            key=f"edit_text_{message_id}_{version}",
        )
        save_col, cancel_col = st.columns(2)

        with save_col:
            save_clicked = st.form_submit_button(
                "Save & Resend",
                use_container_width=True,
            )
        with cancel_col:
            cancel_clicked = st.form_submit_button(
                "Cancel",
                use_container_width=True,
            )

    if cancel_clicked:
        st.session_state.edit_message_id = None
        st.rerun()

    if save_clicked:
        edited_question = edited_question.strip()
        if not edited_question:
            st.error("Question cannot be empty.")
            return

        previous_messages = get_messages_before(conversation_id, message_id)

        updated = update_message_and_remove_following(
            conversation_id,
            message_id,
            user_id,
            edited_question,
        )

        if not updated:
            st.error("Unable to update this message.")
            st.session_state.edit_message_id = None
            return

        previous_user_messages = [
            item for item in previous_messages if item["role"] == "user"
        ]
        if not previous_user_messages:
            update_conversation_title(
                conversation_id,
                edited_question[:45],
                user_id,
            )

        st.session_state.edit_message_id = None

        try:
            with st.spinner("Preparing a new response..."):
                response = generate_mentor_response(
                    previous_messages,
                    edited_question,
                )

            if not isinstance(response, str) or not response.strip():
                raise ValueError("Mentor returned an empty response.")

            save_message(conversation_id, "assistant", response.strip())

        except Exception as error:
            print(
                f"Mentor application error: {type(error).__name__}: {error}",
                flush=True,
            )
            save_message(
                conversation_id,
                "assistant",
                "I'm sorry, something went wrong while preparing my response. "
                "Please try again.",
            )

        st.rerun()


# ==========================================================
# 13. CHAT SUBMISSION HANDLER
# ==========================================================

def handle_user_query(user_query, user_id, visible_messages):
    user_query = user_query.strip()
    if not user_query:
        return

    conversation_id = st.session_state.active_conversation

    if conversation_id is None:
        conversation_id = create_conversation(user_id, user_query[:45])
        st.session_state.active_conversation = conversation_id
    elif not visible_messages:
        update_conversation_title(conversation_id, user_query[:45], user_id)

    save_message(conversation_id, "user", user_query)

    saved_messages = get_messages(conversation_id)
    previous_messages = saved_messages[:-1]

    try:
        with st.chat_message("assistant", avatar=":material/psychology:"):
            status = st.status("Thinking... Please wait.", expanded=False)

            try:
                response = generate_mentor_response(
                    previous_messages,
                    user_query,
                )

                if not isinstance(response, str) or not response.strip():
                    raise ValueError("Mentor returned an empty response.")

                response = response.strip()
                save_message(conversation_id, "assistant", response)
                status.update(
                    label="Response generated successfully.",
                    state="complete",
                    expanded=False,
                )
                st.markdown(response)

            except Exception as error:
                status.update(
                    label="Unable to generate response.",
                    state="error",
                    expanded=True,
                )
                print(
                    f"Mentor application error: {type(error).__name__}: {error}",
                    flush=True,
                )
                error_message = (
                    "I'm sorry, something went wrong while preparing "
                    "my response. Please try again."
                )
                save_message(conversation_id, "assistant", error_message)
                st.error(error_message)

    except Exception as error:
        print(
            f"Frontend error: {type(error).__name__}: {error}",
            flush=True,
        )
        st.error("Unable to display the mentor response.")

    st.rerun()


# ==========================================================
# 14. MAIN APPLICATION
# ==========================================================

def main_application():
    user = st.session_state.user
    user_id = user["id"]

    render_sidebar(user)

    st.markdown("<div style='display:flex;align-items:center;justify-content:space-between;padding:4px 0;'><div style='font-size:20px;font-weight:700;color:#0F172A;letter-spacing:-0.4px;'>VivekaSutra <span style='color:#2563EB;'>AI</span> <span class='corpus-badge'>Epics & Upanishads</span></div><div style='font-size:12px;color:#64748B;font-weight:500;'>Grounded Mentorship Engine</div></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">'
        'A thoughtful conversation, whenever you need one.'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    conversation_id = st.session_state.active_conversation
    messages = []

    if conversation_id is not None:
        owned = get_owned_conversation(conversation_id, user_id)

        if owned is None:
            st.session_state.active_conversation = None
            st.session_state.edit_message_id = None
            st.rerun()

        messages = get_messages(conversation_id)

        for message in messages:
            avatar = (
                ":material/person:"
                if message["role"] == "user"
                else ":material/psychology:"
            )

            with st.chat_message(message["role"], avatar=avatar):
                st.markdown(message["content"])

                if message["role"] == "user":
                    if st.button(
                        "✏️ Edit",
                        key=f"edit_button_{message['id']}",
                    ):
                        st.session_state.edit_message_id = message["id"]
                        st.session_state.edit_form_version += 1
                        st.rerun()

                    if st.session_state.edit_message_id == message["id"]:
                        render_edit_form(message, conversation_id, user_id)

    else:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        _, welcome_column, _ = st.columns([1, 3, 1])

        with welcome_column:
            st.markdown(
                """
                <div class="hero-card">
                    <div class="welcome-title">What can we help you resolve today?</div>
                    <div class="welcome-subtitle">
                        Wisdom grounded in classical philosophy (Valmiki Ramayana, Upanishads, Yoga Vasishta). 
                        Ask about ethical decisions, emotional balance, or career and relationship dilemmas.
                    </div>
                    <div class="prompt-grid">
                        <span class="prompt-pill">Maintaining equanimity under heavy responsibility</span>
                        <span class="prompt-pill">Resolving conflict between ambition and duty</span>
                        <span class="prompt-pill">Overcoming mental fatigue & detachment</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------
    # CHATGPT-STYLE COMPOSER WITH BUILT-IN MICROPHONE
    # ------------------------------------------------------

    if st.session_state.edit_message_id is None:

        # Important: set the chat_input's value BEFORE creating the widget.
        # This allows a recognized transcript to appear inside the composer.
        pending_transcript = st.session_state.pending_voice_transcript

        if pending_transcript:
            st.session_state.chat_composer = pending_transcript
            st.session_state.pending_voice_transcript = None

        prompt = st.chat_input(
            "Type your question to the mentor...",
            key="chat_composer",
            accept_audio=True,
            audio_sample_rate=16000,
            submit_mode="disable",
        )

        if prompt is not None:
            typed_text = (prompt.text or "").strip()
            recorded_audio = prompt.audio

            # If audio was recorded, transcribe it first.
            # Do NOT send it to the mentor immediately.
            if recorded_audio is not None:
                audio_bytes = recorded_audio.getvalue()
                audio_hash = hashlib.sha256(audio_bytes).hexdigest()

                if audio_hash == st.session_state.last_processed_audio_hash:
                    st.info(
                        "This recording was already transcribed. "
                        "Please record a new message if needed."
                    )
                else:
                    selected_language = st.session_state.get(
                        "voice_language",
                        "English (India)",
                    )
                    language_code = LANGUAGE_OPTIONS.get(
                        selected_language,
                        "en-IN",
                    )

                    try:
                        with st.spinner("Converting your voice to text..."):
                            transcript = transcribe_voice(
                                audio_bytes,
                                language_code,
                            )

                        if not transcript:
                            st.warning(
                                "No speech was detected. Please record again."
                            )
                        else:
                            st.session_state.last_processed_audio_hash = audio_hash
                            st.session_state.pending_voice_transcript = transcript
                            st.rerun()

                    except Exception as error:
                        st.error(str(error))

            # Normal typed message: send to the existing RAG mentor pipeline.
            elif typed_text:
                handle_user_query(typed_text, user_id, messages)

    else:
        st.info("Finish editing the selected message to continue chatting.")


# ==========================================================
# 15. APPLICATION ENTRY POINT
# ==========================================================

if st.session_state.user is None:
    authentication_page()
else:
    user_id = st.session_state.user["id"]

    if st.session_state.rename_conversation_id is not None:
        rename_dialog(
            st.session_state.rename_conversation_id,
            user_id,
        )

    if st.session_state.delete_conversation_id is not None:
        delete_dialog(
            st.session_state.delete_conversation_id,
            user_id,
        )

    main_application()
