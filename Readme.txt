📘 MEDICAL CHATBOT - USER GUIDE

This project is a medical diagnosis assistant powered by LangChain, Hugging Face LLMs, and FAISS vector search. 
It allows users to describe their symptoms and receive a likely diagnosis with medication, timetable, and prevention tips.

---

📁 PROJECT STRUCTURE:

medical-chatbot/
├── Final-medibot.py           ← Streamlit web app using Mistral
├── Final-medibotDS.py         ← Streamlit web app using DeepSeek LLM
├── Final-medibotPHI.py        ← Streamlit web app using Microsoft Phi
├── create_memory_with_llm.py  ← Command-line LLM interaction script
├── create_memory_for_llm.py   ← PDF ingestion & FAISS vector embedding script
├── vectorstore/               ← Folder where FAISS vector index is stored
│   └── db_faiss/
├── books/                     ← Place your medical PDFs here
├── .env                       ← Your Hugging Face API token goes here
├── Pipfile                    ← Dependency list for Pipenv
├── Pipfile.lock               ← Auto-generated dependency lock file
└── README.txt                 ← You're reading this!

---

🔧 SETUP INSTRUCTIONS:

🧪 Optional: Create a virtual environment (only if you're not using Pipenv)
    pip install virtualenv
    virtualenv venv
    source venv/bin/activate  (Linux/macOS)
    .\venv\Scripts\activate   (Windows)

1️⃣ Install Pipenv (if not already):
    pip install pipenv

2️⃣ Navigate to the project folder:
    cd path/to/medical-chatbot

3️⃣ Install dependencies:
    pipenv install

4️⃣ [Optional] Activate Pipenv environment:
    pipenv shell

    ✅ OR: Use `pipenv run` directly without activating:
    pipenv run python script.py
    pipenv run streamlit run Final-medibot.py

5️⃣ Create a `.env` file and add your Hugging Face API key:
    HF_TOKEN=your_huggingface_api_key_here

6️⃣ Place your medical PDFs into the `books/` folder.

7️⃣ Run the ingestion script to build the FAISS knowledge base:
    pipenv run python create_memory_for_llm.py

---

💻 RUNNING IN VISUAL STUDIO CODE (VS CODE)

1. Open the entire project folder in VS Code.

2. Press `Ctrl+Shift+P` (or `Cmd+Shift+P` on macOS)

3. Search and select:
   ➤ `Python: Select Interpreter`  
   ➤ Choose the one labeled `(Pipenv)` — VS Code will now use the correct environment.

4. Open your script (e.g., `Final-medibot.py`) and:
   ➤ Click the **▶ Run** button at the top-right  
   ➤ Or right-click in the code and select **"Run Python File in Terminal"**

5. Alternatively, open the terminal in VS Code and run:
    pipenv run streamlit run Final-medibot.py

---

🚀 RUN THE APPLICATION (CLI or Streamlit):

▶ Streamlit apps (choose one):
    pipenv run streamlit run Final-medibot.py           # Mistral
    pipenv run streamlit run Final-medibotDS.py         # DeepSeek
    pipenv run streamlit run Final-medibotPHI.py        # Microsoft Phi

▶ CLI-based chatbot:
    pipenv run python create_memory_with_llm.py

---

📌 NOTES:

- All answers are based ONLY on the medical PDFs you provide.
- Ensure the vectorstore exists at `vectorstore/db_faiss/`.
- Models used:
  - LLM: `mistralai/Mistral-7B-Instruct-v0.3`
  - Embeddings: `sentence-transformers/all-MiniLM-L6-v2`

---

📞 SUPPORT:

If something doesn’t work:
- Double-check `.env` has your valid Hugging Face token
- Ensure PDFs are placed in the `books/` folder
- Re-run: `pipenv install` if dependencies break

---

Happy diagnosing! 🩺💊
