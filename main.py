from src.agent import build_workflow
from dotenv import load_dotenv

load_dotenv()

def run_query(query: str):
    print(f"\n{'='*50}")
    print(f"QUERY: {query}")
    print(f"{'='*50}\n")
    
    app = build_workflow()
    
    # We invoke the graph
    final_state = app.invoke({"question": query})
    print("\n---FINAL GENERATION---")
    print(final_state.get("generation", "No generation produced."))
    print("\n")

if __name__ == "__main__":
    queries = [
        # Test 1: RAG route and direct calculation
        "What was Apple's gross margin percentage in 2023, and what is the difference between that and the 2022 margin?",
        
        # Test 2: Web Search forced route (or fallback)
        "What is the latest news regarding Apple stock today?",
        
        # Test 3: Complex combination (RAG + calculation)
        "Calculate the ratio of Apple's 2023 Operating income to Net income based on the 10-K."
    ]
    
    for q in queries:
        run_query(q)
