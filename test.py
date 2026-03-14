import os
import re
import streamlit as st
from dotenv import load_dotenv, find_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

# Load environment variables
load_dotenv(find_dotenv())
os.environ["STREAMLIT_SERVER_ENABLE_WATCHER"] = "false"

DB_FAISS_PATH = "vectorstore/db_faiss"

@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db

def set_custom_prompt(custom_prompt_template):
    return PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])

def load_llm():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing from environment variables")
    return ChatOpenAI(
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        model="deepseek/deepseek-chat-v3-0324:free",
        temperature=0.5,
        max_tokens=512
    )

def main():
    st.title("🧠 MediCheck")
    st.markdown("Describe your symptoms. We'll analyze and suggest likely conditions.")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg['role']).markdown(msg['content'])

    prompt = st.chat_input("Enter Your Symptoms (comma-separated):")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})

        # ---- Prompt Template for Top Disease ----
        DIAGNOSIS_TEMPLATE = """
        You are a medical diagnosis assistant.

        Instructions:
        1. Based on the context below, summarize the most probable disease and treatment.
        2. Use the following format exactly:

        ---
        *Disease*: <name>

        *Cure & Prevention*:
        - <bullet points>

        *Medication*:
        - <Drug Name>: <Dosage> — <Time of Day>

        *Timetable*:
        - Morning: <what to do>
        - Afternoon: <what to do>
        - Night: <what to do>

        *Note*: If uncertain, say “Not enough information to determine.”
        ---

        Context: {context}
        Question: {question}
        """

        try:
            vectorstore = get_vectorstore()
            retriever = vectorstore.as_retriever(search_kwargs={'k': 5})
            qa_chain = RetrievalQA.from_chain_type(
                llm=load_llm(),
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": set_custom_prompt(DIAGNOSIS_TEMPLATE)}
            )

            # Process user symptoms
            user_symptoms = [s.strip().lower() for s in re.split(',|and|with|but|also', prompt) if s.strip()]
            response = qa_chain.invoke({"query": prompt})
            docs = response['source_documents']

            # ---- Ranking Diseases ----
            ranked = []
            for doc in docs:
                content = doc.page_content.lower()
                lines = doc.page_content.strip().splitlines()
                disease = lines[0].strip().title() if lines else "Unknown Disease"
                matched = [s for s in user_symptoms if s in content]
                missing = list(set(user_symptoms) - set(matched))
                score = round((len(matched) / len(user_symptoms)) * 100) if user_symptoms else 0
                ranked.append({
                    "disease": disease,
                    "score": score,
                    "matched": matched,
                    "missing": missing
                })

            ranked = sorted(ranked, key=lambda x: x["score"], reverse=True)

            # ---- Display Ranked Diseases ----
            disease_output = "### 🧠 Possible Conditions:\n"
            for i, d in enumerate(ranked, 1):
                disease_output += f"**{i}. {d['disease']}** ({d['score']}%)\n"
                disease_output += f"- Matched Symptoms: {', '.join(d['matched']) or 'None'}\n"
                disease_output += f"- Missing Symptoms: {', '.join(d['missing']) or 'None'}\n\n"

            st.chat_message("assistant").markdown(disease_output)
            st.session_state.messages.append({'role': 'assistant', 'content': disease_output})

            # ---- Top Match Diagnosis ----
            if ranked and ranked[0]["score"] > 0:
                top_response = qa_chain.invoke({"query": ranked[0]["disease"]})
                st.chat_message("assistant").markdown(top_response["result"])
                st.session_state.messages.append({'role': 'assistant', 'content': top_response["result"]})

        except Exception as e:
            st.error(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
