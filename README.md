# RAG FAQ Chatbot
Answers questions only from `data/faq.csv` (made-up sample data).

## Setup
    python -m venv venv
    venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    set GROQ_API_KEY=your_key      # PowerShell: $env:GROQ_API_KEY="your_key"
                                   # macOS/Linux: export GROQ_API_KEY=your_key

## Run
    streamlit run app.py
    python evaluate.py             # creates test_report.csv

## How it works
Question -> embedding -> FAISS top-3 -> threshold check -> Groq LLM with context -> answer and sources
