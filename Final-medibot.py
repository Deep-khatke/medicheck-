import os
os.environ["STREAMLIT_SERVER_ENABLE_WATCHER"] = "false"  # Critical fix

import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings  # Updated import
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint

## Uncomment the following files if you're not using pipenv as your virtual environment manager
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())


DB_FAISS_PATH="vectorstore/db_faiss"
@st.cache_resource
def get_vectorstore():
    embedding_model=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db=FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt(custom_prompt_template):
    prompt=PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt


def load_llm(huggingface_repo_id, HF_TOKEN):
    llm = HuggingFaceEndpoint(
        repo_id=huggingface_repo_id,
        task="text-generation",  # Explicitly specify task
        temperature=0.5,
        token=HF_TOKEN,  # Move token out of model_kwargs
        model_kwargs={"max_length": 512}  # Remove quotes from 512
)

    return llm


def main():
    st.title("MediCheck! \n Describe Your Symptoms. We'll Do the Rest.")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt=st.chat_input("Enter Your Symptoms:")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role':'user', 'content': prompt})

        CUSTOM_PROMPT_TEMPLATE = """
                You are a medical diagnosis assistant.
                
                Instructions:
                1. The patient will give symptoms.
                2. You must diagnose the most likely disease based strictly on the provided context.
                3. Your response must be *brief, to-the-point, and structured exactly* as follows:
                
                ---
                *Disease*: <name>
                
                *Cure & Prevention*:
                - <1-2 bullets with preventive care>
                
                *Medication*:
                
                - <Drug Name>: <Dosage> — <Time of Day>
                - <Drug Name>: <Dosage> — <Time of Day>
                
                *Timetable*:
                - Morning: <Medication or care>
                - Afternoon: <Medication or care>
                - Night: <Medication or care>
                
                *Note*: If diagnosis or medication is unclear from context, respond with “Not enough information to determine.”
                ---
                Only use information from the context provided. Do NOT include book references or elaborate explanations.
                Do NOT say "the treatment depends..." or refer to general practices.
                Just state the most probable diagnosis and action based on the data.
                
                Context: {context}  
                Question: {question}
                """
        
        HUGGINGFACE_REPO_ID="mistralai/Mistral-7B-Instruct-v0.3"
        HF_TOKEN=os.environ.get("HF_TOKEN")

        try: 
            vectorstore=get_vectorstore()
            if vectorstore is None:
                st.error("Failed to load the vector store")

            qa_chain=RetrievalQA.from_chain_type(
                llm=load_llm(huggingface_repo_id=HUGGINGFACE_REPO_ID, HF_TOKEN=HF_TOKEN),
                chain_type="stuff",
                retriever=vectorstore.as_retriever(search_kwargs={'k':3}),
                return_source_documents=True,
                chain_type_kwargs={'prompt':set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
            )

            response=qa_chain.invoke({'query':prompt})

            result=response["result"]
            source_documents=response["source_documents"]
            result_to_show=result #+"\nSource Docs:\n"+str(source_documents)
            #response="Hi, I am MediBot!"
            st.chat_message('assistant').markdown(result_to_show)
            st.session_state.messages.append({'role':'assistant', 'content': result_to_show})

        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()