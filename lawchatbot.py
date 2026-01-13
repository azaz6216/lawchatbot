import streamlit as st
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 🔊 Voice
from gtts import gTTS
from streamlit_mic_recorder import mic_recorder



# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="Smart Legal Assistant",
    layout="centered"
)

# ----------------------------------
# SESSION STATE
# ----------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "clear_input" not in st.session_state:
    st.session_state.clear_input = False

# ----------------------------------
# BOXED HEADING (DESIGN UNCHANGED)
# ----------------------------------
st.markdown("""
<style>
.header-box {
    background: linear-gradient(90deg,#111827, #2563eb);
    padding: 20px;
    border-radius: 10px;
    text-align: center;
    color: white;
    margin-bottom: 25px;
    overflow: hidden;
}
.header-title {
    font-size: 30px;
    font-weight: 700;
    margin-bottom: 8px;
}
@keyframes moveLeftToRight {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}
.header-subtitle {
    font-size: 15px;
    white-space: nowrap;
    display: inline-block;
    animation: moveLeftToRight 12s linear infinite;
}
</style>

<div class="header-box">
    <div class="header-title">⚖️ Smart Legal Assistant</div>
    <div class="header-subtitle">
        A Chatbot for Worker Rules in Bangladesh | <b>Bangladesh Labour Act, 2006</b>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------------------------
# SIDEBAR CHAT HISTORY
# ----------------------------------
st.sidebar.title("🕘 Chat History")

if st.session_state.chat_history:
    for i, chat in enumerate(reversed(st.session_state.chat_history), 1):
        st.sidebar.markdown(f"**{i}. {chat['question'][:50]}**")
else:
    st.sidebar.info("No questions yet.")

# ----------------------------------
# LOAD MODELS
# ----------------------------------
@st.cache_resource
def load_models():
    BASE = r"C:\Users\User\Desktop\lawChatbot"

    tfidf = joblib.load(f"{BASE}/tfidf_vectorizer.pkl")
    tfidf_matrix = joblib.load(f"{BASE}/tfidf_matrix.pkl")

    bert_model = SentenceTransformer(f"{BASE}/bert_model")
    bert_embeddings = np.load(f"{BASE}/bert_embeddings.npy")

    kb = pd.read_csv(f"{BASE}/knowledge_base.csv")
    df = pd.read_csv(f"{BASE}/final_dataset.csv")

    return tfidf, tfidf_matrix, bert_model, bert_embeddings, kb, df

tfidf, tfidf_matrix, bert_model, bert_embeddings, kb, df = load_models()

# ----------------------------------
# HELPER FUNCTIONS
# ----------------------------------
def is_overview_query(query):
    q = query.lower()
    return any(x in q for x in [
        "tell me about", "describe", "explain", "overview",
        "what is", "শিল্প বিরোধ সম্পর্কে", "ব্যাখ্যা কর","সম্পর্কে বলুন","কি"
    ])

def handle_basic_questions(query):
    q = query.lower()
    responses = {
        "who are you": "I am a Smart Legal Assistant designed to help workers understand labour rules in Bangladesh.",
        "tell me about you": "I am an AI-based chatbot that provides legal guidance under the Bangladesh Labour Act, 2006.",
        "what can you do": "I can answer questions related to worker rules, rights, and labour laws in Bangladesh.",
        "are you a lawyer": "No. I am an automated legal assistant, not a licensed lawyer.",
        
        "আপনি কে": "আমি একজন স্মার্ট আইনি সহকারী যা কর্মীদের বাংলাদেশের শ্রম বিধি বুঝতে সাহায্য করার জন্য ডিজাইন করা হয়েছে।",
        "আপনার সম্পর্কে আমাকে বলুন": "আমি একটি AI-ভিত্তিক চ্যাটবট যেটি বাংলাদেশ শ্রম আইন, 2006 এর অধীনে আইনি নির্দেশনা প্রদান করে।",
        "আপনি কি করতে পারেন": "আমি বাংলাদেশের শ্রমিক বিধি, অধিকার এবং শ্রম আইন সম্পর্কিত প্রশ্নের উত্তর দিতে পারি।",
        "আপনি কি একজন আইনজীবী": "না। আমি একজন স্বয়ংক্রিয় আইনি সহকারী, লাইসেন্সপ্রাপ্ত আইনজীবী নই।"
        
    }
    for k, v in responses.items():
        if k in q:
            return v
    return None

def kb_retrieve(query):
    q_emb = bert_model.encode([query])
    kb_emb = bert_model.encode(kb["content"].tolist())
    scores = cosine_similarity(q_emb, kb_emb)[0]
    return kb.iloc[scores.argmax()]["content"]

def qa_retrieve(query, threshold=0.4):
    q_emb = bert_model.encode([query])
    scores = cosine_similarity(q_emb, bert_embeddings)[0]
    if scores.max() < threshold:
        return None
    return df.iloc[scores.argmax()]["Answer"]





def detect(text):

    # 1️⃣ Bangla (Unicode)
    for ch in text:
        if '\u0980' <= ch <= '\u09FF':
            return "bn"

    # 2️⃣ English (A–Z only)
    if any('a' <= ch.lower() <= 'z' for ch in text):
        return "en"

    else:
        return "other"


def hybrid_chatbot(query):

    # 1️⃣ Detect language FIRST
    
    lang = detect(query)
   

    # ❌ Unsupported language → stop immediately
    if lang not in ["bn", "en"]:
        return (
            "Sorry, I only support Bangla and English. "
            "Please ask a question related to worker rules "
            "under the Bangladesh Labour Act, 2006 "
            "using Bangla or English language."
        )

    # 2️⃣ Basic conversational questions
    basic = handle_basic_questions(query)
    if basic:
        return basic

    # 3️⃣ Overview / conceptual questions → Knowledge Base
    if is_overview_query(query):
        return kb_retrieve(query)

    # 4️⃣ Specific Q&A retrieval
    ans = qa_retrieve(query)

    # 5️⃣ No answer found → language-specific fallback
    if ans is None:
        if lang == "en":
            return (
                "Sorry, I could not find a relevant answer. "
                "Please ask a question related to worker rules "
                "under the Bangladesh Labour Act, 2006."
            )
        else:  
            return (
                "দুঃখিত, আমি একটি প্রাসঙ্গিক উত্তর খুঁজে পাইনি। "
                "বাংলাদেশ শ্রম আইন, ২০০৬ এর অধীনে শ্রমিক বিধি সম্পর্কিত "
                "একটি প্রশ্ন জিজ্ঞাসা করুন।"
            )

    # 6️⃣ Valid answer
    return ans



# ----------------------------------
# INPUT AREA (DESIGN UNCHANGED)
# ----------------------------------

query = st.text_area(
        "📝 Enter your legal question:",
        value="" if st.session_state.clear_input else "",
        placeholder="Tell me about the Industrial Disputes Act?\ শিল্প বিরোধ কিভাবে উত্থাপন করা হয়?",
        height=120
    )

# Reset clear_input flag AFTER it is applied
if st.session_state.clear_input:
    st.session_state.clear_input = True

# ----------------------------------
# OUTPUT (ONE CLICK)
# ----------------------------------
if st.button("🔍 Get Answer"):
    if query.strip() == "":
        st.warning("⚠️ Please enter a question.")
    else:
        with st.spinner("⏳ Processing..."):
            answer = hybrid_chatbot(query)

        # Save to history
        st.session_state.chat_history.append({
            "question": query,
            "answer": answer
        })

        st.subheader("✅ Answer")
        st.markdown(
            f"""
            <div style="
              background-color:#f8fafc;
              padding:18px;
              border-radius:10px;
              border-left:6px solid #2563eb;
              font-size:16px;
              line-height:1.6;">
            {answer}
            </div>
            """,
            unsafe_allow_html=True
        )

        # 🔊 Voice output
        try:
            lang = "bn" if any("\u0980" <= c <= "\u09FF" for c in answer) else "en"
            tts = gTTS(answer, lang=lang)
            tts.save("answer.mp3")
            st.audio("answer.mp3")
        except:
            pass

        # Clear input for next question
        st.session_state.clear_input = True

# ----------------------------------
# FOOTER 
# ----------------------------------
st.divider()
st.caption(
    "🎓 Smart Legal Assistant | Bangladesh\n"
    "👤 Developed by: Md Azaz Ahamed | Department of CSE | Daffodil International University"
)
