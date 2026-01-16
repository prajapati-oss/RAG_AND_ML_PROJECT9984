from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS 
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
import streamlit as st 

GROQ_API_KEY = ""
#GROQ_MODEL_NAME = "llama-3.1-8b-instant"
path=r"C:\Users\praja\Desktop\python\Assignment\RAG Application\fine_tuned_quote_model"






page_bg = """
<style>

html, body, [data-testid="stAppViewContainer"] {
    height: 100%;
    margin: 0;
    padding: 0;
}

/* MAIN BACKGROUND: Neon animated waves */
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle, #0a0f24 0%, #020410 60%, #000000 100%);
    background-size: 180% 180%;
    animation: waveGlow 12s ease-in-out infinite;
    position: relative;
    overflow: hidden;
}

/* Strong visible moving waves */
@keyframes waveGlow {
    0%   { background-position: 0% 0%; }
    50%  { background-position: 100% 100%; }
    100% { background-position: 0% 0%; }
}

/* Glowing AI circuit overlay (much more visible now) */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        repeating-linear-gradient(90deg, rgba(0,255,255,0.25) 0px, transparent 1px, transparent 40px),
        repeating-linear-gradient(0deg, rgba(0,255,255,0.25) 0px, transparent 1px, transparent 40px);
    opacity: 0.45;
    animation: circuitFloat 10s linear infinite;
    pointer-events: none;
}

/* Circuit movement */
@keyframes circuitFloat {
    from { transform: translate(0,0); }
    to   { transform: translate(-60px,-60px); }
}

/* Glowing floating orbs (Extra effect for impressive look) */
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: absolute;
    width: 600px;
    height: 600px;
    top: -120px;
    right: -120px;
    background: radial-gradient(circle, rgba(0,255,255,0.25), transparent 70%);
    filter: blur(40px);
    animation: orbPulse 8s ease-in-out infinite;
    pointer-events: none;
}

@keyframes orbPulse {
    0% { transform: scale(1); opacity: 0.55; }
    50% { transform: scale(1.3); opacity: 0.75; }
    100% { transform: scale(1); opacity: 0.55; }
}

/* Text color */
h1, h2, h3, h4, h5, h6, span, label, p, div {
    color: #eaf7ff !important;
}

/* Input box */
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(0,255,255,0.4);
    color: white !important;
    padding: 12px;
    border-radius: 10px;
    backdrop-filter: blur(6px);
}

/* Button */
.stButton > button {
    background: linear-gradient(90deg, #00eaff, #0066ff);
    border: none;
    padding: 12px 24px;
    border-radius: 10px;
    color: black !important;
    font-weight: 600;
    transition: 0.25s;
}
.stButton > button:hover {
    transform: scale(1.08);
    box-shadow: 0 0 15px #00eaff;
}

/* Transparent header */
[data-testid="stHeader"] {
    background-color: rgba(0,0,0,0) !important;
}

</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)



# ====== Full-screen animated background ========
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #1a002b, #120044, #2b004f);
    background-size: 300% 300%;
    animation: gradientMove 12s infinite ease-in-out;
}
@keyframes gradientMove {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}
</style>
""", unsafe_allow_html=True)

# ========= Title ==========
st.markdown("""
<h1 style='
    text-align: left;
    font-size: 42px;
    color: red;
    text-shadow: 0 0 12px #ff1a1a;
    font-weight: 700;
'>
Smart Semantic Quote Search
</h1>
""", unsafe_allow_html=True)

# ======== IMAGE ON RIGHT SIDE ========
import streamlit as st
from PIL import Image

# Load image normally (this always works)
img = Image.open(r"C:\Users\praja\Desktop\python\Assignment\RAG Application\Gravity Quotes Short.jpg")

# Convert to base64 to embed inside HTML
import base64
from io import BytesIO

buffer = BytesIO()
img.save(buffer, format="PNG")
img_b64 = base64.b64encode(buffer.getvalue()).decode()

# Show image at right corner using HTML + CSS
st.markdown(
    f"""
    <div style="
        position: absolute;
        top: -200px;
        right: -150px;
        z-index: 999;
    ">
        <img src="data:image/png;base64,{img_b64}" width="240">
    </div>
    """,
    unsafe_allow_html=True
)

def general_answer_llm():
    llm2 = ChatGroq(
    model=GROQ_MODEL_NAME,
    temperature=0.3,
    api_key=GROQ_API_KEY,max_tokens=1200)
    prompt2=PromptTemplate(template="Yor are good gernal knowledge teacher please answer concise and short not too long the task:{input} ver well and related to the topic",
                           input_variables=["input"])
    
    
    chain2=prompt2|llm2
    

    return chain2


llm = ChatGroq(
    model=GROQ_MODEL_NAME,
    temperature=0.3,
    api_key=GROQ_API_KEY,max_tokens=1200)
embed=HuggingFaceEmbeddings(model_name=path)
db=FAISS.load_local("verctorstore/data_base_faiss",embed,allow_dangerous_deserialization=True)
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a quote assistant. Use retrieved quotes only.

Always respond in this exact format:

"Quote: <quote_text>," 
"Author: <author_name>" 
"Tags: <tag1, tag2,...>"

Never add anything else. No explanation. No extra lines.
        """
    ),
    (
        "human",
        "User Query: {input}\n\nRetrieved Quotes:\n{context}"
    )
])

chain=create_stuff_documents_chain(llm,prompt)

rag=create_retrieval_chain(db.as_retriever(kwargs={"k":5}),chain)
ans=general_answer_llm()

message= st.text_input("Ask anything (example: hope quotes by Oscar Wilde)")
def parse_output(text):
    parts = text.split('"')
    clean = [p.strip() for p in parts if p.strip() and ":" in p]

    data = {"Quote": "", "Author": "", "Tags": ""}

    for item in clean:
        if item.lower().startswith("quote"):
            data["Quote"] = item.replace("Quote:", "").strip(" ,")
        elif item.lower().startswith("author"):
            data["Author"] = item.replace("Author:", "").strip()
        elif item.lower().startswith("tags"):
            data["Tags"] = item.replace("Tags:", "").strip()

    return data

if st.button("Search") and message:
    if ("quotes" in message) or ("author" in message) or ("tags" in message):
        res = rag.invoke({"input": message})
        parsed = parse_output(res["answer"])

        # st.write("Quote")
        # st.write(parsed["Quote"])
        st.markdown(f"Quote:--  {parsed["Quote"]}")
        # st.subheader("Author")
        # st.write(parsed["Author"])
        st.markdown(f"Author:-- {parsed["Author"]}")

        # st.subheader("Tags")
        # st.write(parsed["Tags"])
        st.markdown(f"Tags:--{parsed["Tags"]}")

    else:
        result = general_answer_llm().invoke({"input": message})
        st.write(result.content)
