import pickle 
import pandas as pd 
import streamlit as st
import pickle

with open("myfirstmode", "rb") as f:  # use "rb" for reading in binary mode
    model = pickle.load(f)

with open("myfsecondmodel", "rb") as g:  # use "rb" for reading in binary mode
    res2= pickle.load(g)

import base64

image_path = r"C:\Users\praja\Desktop\python\Assignment\simply-soft-gradation-technology-background-free-vector.jpg"

# Convert image to base64
with open(image_path, "rb") as img_file:
    encoded_img = base64.b64encode(img_file.read()).decode()

# Apply background to Streamlit main container
st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    background: url("data:image/webp;base64,{encoded_img}") no-repeat center center fixed;
    background-size: cover;
}}

[data-testid="stHeader"] {{
    background: rgba(0,0,0,0);
}}

[data-testid="stSidebar"] {{
    background: rgba(255,255,255,0.5);
    backdrop-filter: blur(4px);
}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<h1 style='
    text-align: left;
    font-size: 42px;
    color: red;
    text-shadow: 0 0 12px #ff1a1a;
    font-weight: 700;
'>
AI Ticket & Entity Extractor
</h1>
""", unsafe_allow_html=True)


st.markdown("""
<style>

div[data-testid="PredictUrgency"] > button {
    background-color: #4b8bff !important;
    color: white !important;
    border-radius: 6px !important;
    padding: 8px 16px !important;
    font-size: 16px !important;
    border: none !important;
}

/* Hover */
div[data-testid="PredictUrgency"] > button:hover {
    background-color: #276de8 !important;
}

/* Prevent red click effect */
div[data-testid="PredictUrgency"] > button:active,
div[data-testid="PredictUrgency"] > button:focus {
    background-color: #4b8bff !important;
    color: white !important;
    outline: none !important;
    box-shadow: none !important;
}

</style>
""", unsafe_allow_html=True)





# Create two side-by-side columns
col1, col2 = st.columns(2)

# Column 1: Issue Type Prediction
with col1:
        
        st.subheader("Issue Type Prediction")
        ticket_text = st.text_area("Enter ticket text here", key="issue_text")
        product = st.selectbox("Select Product", ['RoboChef Blender', 'Vision LED TV', 'PhotoSnap Cam', 'FitRun Treadmill', 'PowerMax Battery', 'EcoBreeze AC', 'ProTab X1', 'SmartWatch V2', 'SoundWave 300', 'UltraClean Vacuum'], key="issue_product")
        urgency_level_dummy = st.selectbox("Select Urgency Level (dummy for model input)", ["Low", "Medium", "High"], key="issue_urgency")

        
        df = pd.DataFrame({
                "ticket_text": [ticket_text],
                "urgency_level": [urgency_level_dummy],
                "product": [product]
            })
        if st.button("Predict:IssueType"):
            issue_pred = model.predict(df)
            st.markdown(
    f"""
    <p style='color: red; font-size: 20px; font-weight: 600;'>
        Issue Type: {issue_pred[0]}
    </p>
    """,
    unsafe_allow_html=True
)

# Column 2: Urgency Level Prediction
with col2:
    
        st.subheader("Urgency Level Prediction")
        ticket_text2 = st.text_area("Enter ticket text here", key="urgency_text")
        product2 = st.selectbox("Select Product", ['RoboChef Blender', 'Vision LED TV', 'PhotoSnap Cam', 'FitRun Treadmill', 'PowerMax Battery', 'EcoBreeze AC', 'ProTab X1', 'SmartWatch V2', 'SoundWave 300', 'UltraClean Vacuum'], key="urgency_product")
        issuetype= st.selectbox("issuetype", ['Billing Problem', 'General Inquiry', 'Account Access', 'Installation Issue', 'Product Defect', 'Wrong Item', 'Late Delivery'], key="issueype")

        
        df2 = pd.DataFrame({
                "ticket_text": [ticket_text2],
                "product": [product2],
                "issue_type": [issuetype]
            })
            # If you have a separate model for urgency, load it; else using same model
       
        if st.button("Predict:UrgencyLevel",key="PredictUrgency"):
            
             urgency_pred = res2.predict(df2)
             st.markdown(
    f"""
    <p style='color: red; font-size: 20px; font-weight: 600;'>
        Urgency Level: {urgency_pred[0]}
    </p>
    """,
    unsafe_allow_html=True
)

 

    