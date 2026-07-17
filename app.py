#models loading
import joblib
model = joblib.load("resume_classifier.pkl")
encoder = joblib.load("label_encoder.pkl")

import streamlit as st
import pandas

st.set_page_config(
    page_title="RESUME CLASSIFIER",
    page_icon="📰",
    layout="centered"
    
)


# css code ============================= purpose to make app attractive
st.markdown("""
<style>

.stApp{
    background: linear-gradient(135deg,#0f172a,#1e293b,#334155);
    color:white;
}

.main-card{
    background: rgba(255,255,255,0.10);
    backdrop-filter: blur(15px);
    padding:25px;
    border-radius:20px;
    border:1px solid rgba(255,255,255,0.20);
    box-shadow:0 8px 32px rgba(0,0,0,.3);
}

.result-card{
    background: rgba(0,255,120,.12);
    backdrop-filter: blur(10px);
    border-radius:15px;
    padding:20px;
    border:1px solid rgba(0,255,120,.4);
}

div.stButton > button{
    width:100%;
    height:55px;
    font-size:18px;
    font-weight:bold;
    border-radius:15px;
    background:#00c853;
    color:white;
}

div.stButton > button:hover{
    background:#00e676;
}

</style>
""", unsafe_allow_html=True)
# css code=========================================


st.markdown("""
<h1 style='text-align:center;color:white;'>
🤖 Resume Classifier
</h1>
""", unsafe_allow_html=True)

st.markdown('<div class="main-card">', unsafe_allow_html=True)

# uploaded_file = st.file_uploader(
#     "📄 Upload Resume",
#     type=["pdf","docx","txt"]
#)

st.markdown("</div>", unsafe_allow_html=True)

# st.title("RESUME CLASSIFIER")
# st.write("Upload your resume here! and predict suitable job category aq/t your resume")

# resume = st.text_area("Paste your resume here",height=300)

# make upload button and upload resume
uploaded_file = st.file_uploader(
    "Upload Your Resume",
    type=["pdf", "docx", "txt"]
)

# check file is uploaded or not
# if file is not uploaded then below code is not running 
if uploaded_file is not None:
    
    text = ""

    if uploaded_file.name.endswith(".txt"):
             # read files into bytes #converts bytes into normal text
        text = uploaded_file.read().decode("utf-8", errors="ignore")
                                                      # if not a txt data then skip it without any error

    elif uploaded_file.name.endswith(".pdf"):
        import pdfplumber      # used for contain txt from pdf

        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
    # for docx file 
    elif uploaded_file.name.endswith(".docx"):
        from docx import Document

        doc = Document(uploaded_file)
        for para in doc.paragraphs:      # loop for paragraph
            text += para.text + "\n"    #

    if st.button("Predict Category"):

        prediction = model.predict([text])[0]
        category = encoder.inverse_transform([prediction])[0]


#       show predicted result using HTML 
        st.markdown(f"""
            <div class="result-card">
            <h2>🎯 Prediction</h2>
            <h1>{category}</h1>
        </div>
        
        """, unsafe_allow_html=True)




st.divider()


# chat suggestion 
st.subheader("🤖 Career Assistant")
question = st.text_input(
    "Ask about your predicted career..."
)
if question:

    q = question.lower()

    if "skill" in q:
        st.success(
            "You should improve Python, SQL, Machine Learning, Communication and Problem Solving."
        )

    elif "salary" in q:
        st.info(
            "Freshers generally start between ₹4–8 LPA depending on company and skills."
        )

    elif "job" in q:
        st.info(
            "Suitable roles include Software Engineer, ML Engineer, Data Analyst, Data Scientist and AI Engineer."
        )

    elif "project" in q:
        st.success(
            "Build projects like Resume Classifier, Face Recognition, Chatbot, Loan Prediction and Student Placement Prediction."
        )

    elif "roadmap" in q:
        st.write("""
1. Python
2. SQL
3. Machine Learning
4. Deep Learning
5. NLP
6. Streamlit
7. FastAPI
8. GitHub
9. Deploy Projects
""")

    else:
        st.write(
            "Please ask about skills, salary, roadmap, projects or jobs."
        )