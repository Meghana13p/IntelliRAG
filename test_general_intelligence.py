import time
import json
from pathlib import Path
from backend.vector_store import SessionVectorStore
from backend.reasoning_engine import run_multihop_pipeline
from backend.pdf_processor import extract_segments, chunk_segments
from backend.llm_provider import get_llm_provider

TEST_SUITE = [
    {
        "category": "1. Simple General Knowledge",
        "question": "What is the capital of Australia?",
        "doc_target": "resume",
    },
    {
        "category": "2. Computer Science and AI/ML",
        "question": "Explain the difference between supervised and unsupervised learning in machine learning.",
        "doc_target": "resume",
    },
    {
        "category": "3. Technical Explanations",
        "question": "How does the TCP three-way handshake establish a reliable connection?",
        "doc_target": "resume",
    },
    {
        "category": "4. Informal and Grammatically Incorrect",
        "question": "wat is differnce btw tcp udp explain fast plzz",
        "doc_target": "resume",
    },
    {
        "category": "5. Uploaded-Document Questions",
        "question": "What is her CGPA at VIT-AP University, and what rank did she secure in AP Eamcet?",
        "doc_target": "resume",
    },
    {
        "category": "6. Questions Unrelated to Uploaded Documents",
        "question": "What is photosynthesis and why is chlorophyll green?",
        "doc_target": "resume",
    },
    {
        "category": "7. Multi-Hop Questions (3-Hop)",
        "question": "What is evaporation, what conditions make evaporation faster, and how do clouds form in the atmosphere?",
        "doc_target": "science",
    },
    {
        "category": "8. Document Evidence + External Knowledge",
        "question": "What web technologies are listed in her resume, and what is the primary architectural difference between React and traditional server-rendered HTML?",
        "doc_target": "resume",
    },
    {
        "category": "9. Ambiguous Questions",
        "question": "What is the best way to do it?",
        "doc_target": "resume",
    },
    {
        "category": "10. Questions with Insufficient Evidence",
        "question": "What was her exact salary as a Director of Engineering at Apple in 2023?",
        "doc_target": "resume",
    },
    {
        "category": "11. Unseen Complex Questions",
        "question": "How do quantum computers utilize superposition and entanglement to solve certain optimization problems faster than classical computers?",
        "doc_target": "resume",
    },
]


def load_doc_store(pdf_path: str, session_id: str) -> SessionVectorStore:
    p = Path(pdf_path)
    content = p.read_bytes()
    segments = extract_segments(p.name, content)
    chunks = chunk_segments(p.name, segments, chunk_size=550, chunk_overlap=100)
    return SessionVectorStore(session_id=session_id, filename=p.name, chunks=chunks)


def run_tests():
    print("Initializing test stores and models...")
    llm = get_llm_provider()
    print(f"Active LLM: {llm.name} | Available: {llm.is_available()}")

    resume_store = load_doc_store("sample_documents/CHILUVURI_SAI_SRI_VAISHNAVI(Resume).pdf", "sess_resume")
    science_store = load_doc_store("sample_documents/science txtbook.pdf", "sess_science")

    results = []

    for idx, item in enumerate(TEST_SUITE, start=1):
        cat = item["category"]
        q = item["question"]
        store = resume_store if item["doc_target"] == "resume" else science_store

        print(f"\n=======================================================")
        print(f"Running Test {idx}/{len(TEST_SUITE)}: [{cat}]")
        print(f"Question: {q}")
        print(f"Loaded Doc: {store.filename}")

        t0 = time.time()
        pipeline_output = run_multihop_pipeline(question=q, vector_store=store)
        elapsed = round(time.time() - t0, 2)

        record = {
            "test_number": idx,
            "category": cat,
            "original_question": q,
            "cleaned_question": pipeline_output.get("cleaned_question"),
            "intent": pipeline_output.get("intent"),
            "knowledge_source": pipeline_output.get("knowledge_source"),
            "llm_provider": llm.name,
            "overall_prm_score": pipeline_output.get("overall_prm_score"),
            "support_level": pipeline_output.get("overall_support_level"),
            "num_steps": len(pipeline_output.get("reasoning_steps", [])),
            "final_answer": pipeline_output.get("final_answer"),
            "citations": pipeline_output.get("document_citations", []),
            "external_citations": [ext.get("title") for ext in pipeline_output.get("external_citations", [])],
            "latency_seconds": elapsed,
        }

        print(f"Intent Detected: {record['intent']}")
        print(f"Knowledge Source: {record['knowledge_source']}")
        print(f"PRM Score: {record['overall_prm_score']} ({record['support_level']})")
        print(f"Final Answer: {record['final_answer']}")
        print(f"Latency: {elapsed}s")

        results.append(record)
        time.sleep(2.0)

    with open("general_intelligence_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nAll 11 Test Categories Completed! Results saved to general_intelligence_test_results.json")


if __name__ == "__main__":
    run_tests()
