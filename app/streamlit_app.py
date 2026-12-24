import sys
from pathlib import Path

import streamlit as st
from transformers import pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from preprocessing import clean_text

MODEL_ID = "tufanalkhuruj/roman-urdu-sentiment-xlmr"

st.set_page_config(page_title="Roman Urdu Sentiment", page_icon="💬")

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #0F766E, #134E4A);
    padding: 2rem;
    border-radius: 18px;
    margin-bottom: 1.5rem;
}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2.1rem;}
.hero p {color: #CCFBF1; margin: 0.6rem 0 0 0;}
.result {padding: 1.5rem; border-radius: 16px; margin-top: 1rem; border: 2px solid;}
.positive {background: #ECFDF5; border-color: #10B981; color: #065F46;}
.negative {background: #FFF1F2; border-color: #F43F5E; color: #9F1239;}
.label {font-size: 1.8rem; font-weight: 700;}
.track {background: white; border-radius: 10px; height: 12px; margin: 0.8rem 0 0.4rem 0;}
.fill {background: currentColor; border-radius: 10px; height: 12px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model (the first load takes a minute)...")
def load_model():
    return pipeline("text-classification", model=MODEL_ID)


def use_example(sentence):
    st.session_state.text = sentence


if "text" not in st.session_state:
    st.session_state.text = "yaar ye drama bohat acha tha"

st.markdown("""
<div class="hero">
    <h1>💬 Roman Urdu Sentiment Analysis</h1>
    <p>Type a sentence in Roman Urdu and find out if it sounds positive or negative.</p>
</div>
""", unsafe_allow_html=True)

st.write("Try an example")
col1, col2, col3 = st.columns(3)
col1.button("😊 Drama", on_click=use_example, args=["yaar ye drama bohat acha tha"], width="stretch")
col2.button("😠 Phone", on_click=use_example, args=["bilkul bakwas phone hai, paise zaya"], width="stretch")
col3.button("😋 Khana", on_click=use_example, args=["khana bohat mazedar tha"], width="stretch")

col4, col5, col6 = st.columns(3)
col4.button("👏 Work", on_click=use_example, args=["kya kamal ka kaam kiya hai aap ne"], width="stretch")
col5.button("👎 Dislike", on_click=use_example, args=["ye mujhe pasand nahi aaya"], width="stretch")
col6.button("🎬 Movie", on_click=use_example, args=["movie bohat boring thi, time zaya hua"], width="stretch")

text = st.text_area("Your text", key="text", height=120)

if st.button("Analyze sentiment", type="primary", width="stretch"):
    if text.strip():
        clf = load_model()
        result = clf(clean_text(text), truncation=True, max_length=128)[0]
        label = result["label"].lower()
        score = result["score"]
        kind = "positive" if label.startswith("pos") else "negative"
        emoji = "😊" if kind == "positive" else "😞"
        st.markdown(f"""
        <div class="result {kind}">
            <div class="label">{emoji} {label.capitalize()}</div>
            <div class="track"><div class="fill" style="width: {score:.0%}"></div></div>
            <div>Confidence: {score:.0%}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("Please type a sentence first.")

st.divider()
col1, col2 = st.columns(2)
col1.metric("Model", "XLM-RoBERTa")
col2.metric("Test macro F1", "0.825")
st.caption(f"Model: [huggingface.co/{MODEL_ID}](https://huggingface.co/{MODEL_ID})")
