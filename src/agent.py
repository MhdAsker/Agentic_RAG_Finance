from typing import Annotated, Sequence, TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
import json
from dotenv import load_dotenv

from src.vector_store import get_retriever
from src.tools import get_tools

load_dotenv()

# Define State
class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    web_search_required: bool

# Nodes Functions
def retrieve(state: GraphState):
    """Retrieve documents from vector store."""
    print("---RETRIEVE---")
    question = state["question"]
    retriever = get_retriever()
    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}

def grade_documents(state: GraphState):
    """Determines whether the retrieved documents are relevant to the question."""
    print("---GRADE DOCUMENTS---")
    question = state["question"]
    documents = state["documents"]
    
    # LLM grader
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    
    prompt = PromptTemplate(
        template="""You are a grader assessing relevance of a retrieved document to a user question. \n 
        Here is the retrieved document: \n\n {document} \n\n
        Here is the user question: {question} \n
        If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.
        Respond ONLY with 'yes' or 'no'.""",
        input_variables=["question", "document"],
    )
    
    chain = prompt | llm
    
    filtered_docs = []
    web_search = False
    for d in documents:
        score = chain.invoke({"question": question, "document": d.page_content}).content.strip().lower()
        if "yes" in score:
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            web_search = True
            
    # If no documents are relevant, we definitely need web search
    if len(filtered_docs) == 0:
        web_search = True
        
    return {"documents": filtered_docs, "question": question, "web_search_required": web_search}

def web_search_node(state: GraphState):
    """Perform web search and append to documents."""
    print("---WEB SEARCH---")
    question = state["question"]
    documents = state.get("documents", [])
    if documents is None:
        documents = []
    
    # Simple direct tool invocation wrapper
    tools = {t.name: t for t in get_tools()}
    search_tool = tools["web_search"]
    
    docs_search = search_tool.invoke({"query": question})
    web_results = Document(page_content=docs_search, metadata={"source": "web_search"})
    
    documents.append(web_results)
        
    return {"documents": documents, "question": question}

def generate(state: GraphState):
    """Generate answer using documents and tools."""
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    
    # Use tools during generation if needed
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    llm_with_tools = llm.bind_tools(get_tools())
    
    context = "\n\n".join(doc.page_content for doc in documents)
    
    # Chat prompt with context
    messages = [
        ("system", f"You are a helpful financial analyst assistant. Answer the question based on the following context:\n\n{context}\n\nUse the calculator tool if you need to compute numbers (like margins, differences)."),
        ("human", question)
    ]
    
    # This loop handles tool calls by the LLM
    response = llm_with_tools.invoke(messages)
    while response.tool_calls:
        messages.append(response)
        tools = {t.name: t for t in get_tools()}
        for tool_call in response.tool_calls:
            print(f"---CALLING TOOL: {tool_call['name']}---")
            tool = tools[tool_call["name"]]
            tool_msg = tool.invoke(tool_call)
            messages.append(ToolMessage(content=str(tool_msg), tool_call_id=tool_call["id"]))
        response = llm_with_tools.invoke(messages)
    
    return {"documents": documents, "question": question, "generation": response.content}

# Edge routing logic
def route_question(state: GraphState):
    """Route question to web search or RAG."""
    print("---ROUTE QUESTION---")
    question = state["question"]
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    
    # Simple heuristic or LLM based routing:
    prompt = PromptTemplate(
        template="""You are an expert at routing a user question to a vectorstore or web search.
        The vectorstore contains documents related to Apple's 2023 10-K financial report (margins, net sales, R&D).
        Use the vectorstore for questions on these topics. For all other topics, or current events/recent news, use web-search.
        Return ONLY 'web_search' or 'vectorstore'.""",
        input_variables=["question"],
    )
    router = prompt | llm
    
    decision = router.invoke({"question": question}).content.strip().lower()
    if 'web_search' in decision:
        print("---ROUTE JUMP TO WEB SEARCH---")
        return "web_search"
    else:
        print("---ROUTE JUMP TO RAG---")
        return "vectorstore"

def decide_to_generate(state: GraphState):
    """Decide whether to generate or fallback to web search after grading."""
    print("---ASSESS GRADED DOCUMENTS---")
    web_search_required = state["web_search_required"]
    
    if web_search_required:
        print("---DECISION: ALL DOCUMENTS NOT RELEVANT, TO WEB SEARCH---")
        return "web_search"
    else:
        print("---DECISION: GENERATE---")
        return "generate"

# Build Graph
def build_workflow():
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate)
    
    # Build edges
    workflow.set_conditional_entry_point(
        route_question,
        {
            "web_search": "web_search",
            "vectorstore": "retrieve",
        }
    )
    
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "web_search": "web_search",
            "generate": "generate",
        }
    )
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)
    
    app = workflow.compile()
    return app

if __name__ == "__main__":
    app = build_workflow()
    print("Workflow Graph compiled successfully!")
