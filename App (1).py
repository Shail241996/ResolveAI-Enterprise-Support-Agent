import streamlit as st
import os
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from typing import TypedDict
from langgraph.graph import StateGraph, END

st.set_page_config(page_title="ResolveAI - Enterprise Support Agent", page_icon="🛠️", layout="centered")

st.title("🛠️ ResolveAI")
st.caption("Enterprise Support / ITSM Agent  •  Built with LangChain + LangGraph + Groq  •  HCLTech Style Project")

# --- API KEY: Secrets first, then sidebar, saved in session ---
# Secrets me hai to usko hi use karo, warna sidebar wala
try:
    secret_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    secret_key = ""

if "groq_key" not in st.session_state:
    st.session_state.groq_key = secret_key

with st.sidebar:
    st.header("Settings")
    if secret_key:
        st.success("API Key loaded from Secrets ✅")
        st.session_state.groq_key = secret_key
    else:
        typed = st.text_input(
            "Groq API Key",
            type="password",
            value=st.session_state.groq_key,
            key="groq_key_input",
            help="Paste your Groq API Key and press Enter",
        )
        # Enter dabate hi session me save ho jayega
        if typed:
            st.session_state.groq_key = typed
            st.success("Key saved ✅ - Ab neeche ticket likho")

    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Triage Node → Category + Priority")
    st.markdown("2. Solution Node → Step-by-step fix")
    st.markdown("3. Human Check → Auto-resolved or Escalate")
    st.markdown("---")
    st.markdown("Built for: **HCLTech Analyst - Generative AI (E1)**")

api_key = st.session_state.groq_key.strip() if st.session_state.groq_key else ""
if api_key:
    os.environ["GROQ_API_KEY"] = api_key

# --- Pydantic Model ---
class TicketSolution(BaseModel):
    category: str = Field(description="One of IT Support, HR, Password Reset, Network, Software")
    priority: str = Field(description="One of Low, Medium, High")
    summary: str = Field(description="1 line summary of the ticket")
    solution_steps: list[str] = Field(description="Step-by-step solution in simple language, 3 to 5 steps")
    needs_human: bool = Field(description="True if human is needed, otherwise False")

def get_chain():
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)
    parser = JsonOutputParser(pydantic_object=TicketSolution)
    prompt = PromptTemplate(
        template="""You are an ITSM Support Agent at HCLTech.
        First triage the ticket, then give step-by-step solution.
        If you don't know the solution, set needs_human to True.
        Format: {format_instructions}
        Ticket: {ticket}""",
        input_variables=["ticket"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    return prompt | llm | parser

# --- LangGraph ---
class TicketState(TypedDict):
    ticket: str
    category: str
    priority: str
    summary: str
    solution_steps: list
    needs_human: bool

def triage_node(state: TicketState):
    chain2 = get_chain()
    result = chain2.invoke({"ticket": state["ticket"]})
    return {
        "category": result["category"],
        "priority": result["priority"],
        "summary": result["summary"],
        "solution_steps": result["solution_steps"],
        "needs_human": result["needs_human"]
    }

def human_check_node(state: TicketState):
    return {}

def get_app():
    graph = StateGraph(TicketState)
    graph.add_node("triage", triage_node)
    graph.add_node("human_check", human_check_node)
    graph.set_entry_point("triage")
    graph.add_edge("triage", "human_check")
    graph.add_edge("human_check", END)
    return graph.compile()

# --- UI - HAMESHA DIKHEGA, key ho ya na ho ---
st.subheader("Raise a Ticket")

examples = [
    "My password is not resetting, I am not able to login",
    "My laptop is very slow, Outlook is not opening",
    "My Outlook is showing error 0x8004010F, emails are not syncing",
    "I want to understand leave policy, how many casual leaves do I get?",
]

selected = st.selectbox("Try an example ticket:", ["-- Type your own below --"] + examples)
ticket_text = st.text_area("Describe your issue:", value="" if selected.startswith("--") else selected, height=100, placeholder="e.g. My VPN is not connecting...")

# Button hamesha dikhega - isliye page kabhi static nahi lagega
clicked = st.button("🚀 Resolve with AI Agent", type="primary")

if clicked:
    if not api_key:
        st.warning("⚠️ Pehle sidebar me Groq API Key paste karke Enter dabao, phir ye button dabao.")
        st.stop()
    if not ticket_text.strip():
        st.error("Please enter a ticket.")
    else:
        with st.spinner("Agent is working... Triage → Solution → Human Check..."):
            try:
                app = get_app()
                result = app.invoke({"ticket": ticket_text})
            except Exception as e:
                st.error(f"Agent error: {e}")
                st.info("Tip: Check if your Groq API Key is correct and has credits.")
                st.stop()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Category", result["category"])
        with col2:
            st.metric("Priority", result["priority"])
        with col3:
            status = "🔴 Needs Human" if result["needs_human"] else "🟢 Auto-Resolved"
            st.metric("Status", status)

        st.markdown(f"**Summary:** {result['summary']}")
        st.markdown("### ✅ Solution Steps")
        for i, step in enumerate(result["solution_steps"], 1):
            st.markdown(f"**{i}.** {step}")

        if result["needs_human"]:
            st.warning("This ticket has been escalated to Human Support Team.")
        else:
            st.success(">>> Auto-resolved by Agent")

        with st.expander("See Raw JSON (for interview / demo)"):
            st.json(result)
else:
    st.info("👆 Upar ticket likho ya example select karo, phir **Resolve with AI Agent** dabao.")
