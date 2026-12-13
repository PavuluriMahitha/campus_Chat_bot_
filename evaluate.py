"""Runs the test questions and writes test_report.csv."""
import pandas as pd

from rag import RAG, REFUSAL

TESTS = [  # (type, question, expected answer)
    ("factual", "What are the library timings?", "8 AM to 8 PM, Monday to Saturday"),
    ("factual", "What is the minimum attendance required?", "75 percent"),
    ("factual", "What time does the hostel gate close?", "9 PM"),
    ("factual", "When are semester exams held?", "November and April"),
    ("paraphrased", "How many books can I take home?", "4 books for 14 days"),
    ("paraphrased", "What do I pay if I return a book late?", "2 rupees per book per day"),
    ("paraphrased", "I want my paper checked again. What should I do?", "Revaluation form within 10 days"),
    ("paraphrased", "Is there a bus to college?", "Routes within 30 km"),
    ("out-of-dataset", "Who is the Prime Minister of India?", REFUSAL),
    ("out-of-dataset", "What is the tuition fee?", REFUSAL),
    ("out-of-dataset", "Does the college have a swimming pool?", REFUSAL),
]

rag = RAG("data/faq.csv")
rows = []
for kind, question, expected in TESTS:
    actual, hits = rag.answer(question)
    rows.append({
        "type": kind, "question": question, "expected": expected, "actual": actual,
        "top_score": round(hits[0]["score"], 2),
        "grounded (Yes/No)": "",  # fill in after reading each answer
    })
pd.DataFrame(rows).to_csv("test_report.csv", index=False)
print(pd.DataFrame(rows)[["question", "actual", "top_score"]].to_string())
