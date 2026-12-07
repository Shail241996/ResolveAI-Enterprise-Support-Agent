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

# --- API KEY: Check Secrets first, then sidebar ---
try:
    secret_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    secret_key = ""

if "groq_key" not in st.session_state:
    st.session_state.groq_key = secret_key

if "ticket_result" not in st.session_state:
    st.session_state.ticket_result = None

if "final_status" not in st.session_state:
    st.session_state.final_status = None

with st.sidebar:
    st.header("Settings")
    if secret_key:
        st.success("API Key loaded from Secrets")
        st.session_state.groq_key = secret_key
    else:
        typed = st.text_input(
            "Groq API Key",
            type="password",
            value=st.session_state.groq_key,
            key="groq_key_input",
            help="Paste your Groq API Key and press Enter",
        )
        if typed:
            st.session_state.groq_key = typed
            st.success("Key saved - Now enter your ticket below")

    st.markdown("---")
    st.header("Human-in-the-Loop")
    st.markdown("Choose how the agent should handle this ticket:")
    human_mode = st.radio(
        "Human Review Mode",
        [
            "Let AI Decide",
            "Always Ask Human Before Resolving",
            "Always Auto-Resolve (No Human)",
        ],
        index=0,
        help="This is Human-in-the-Loop. It controls whether a human must approve the solution.",
    )
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Triage Node - Category + Priority")
    st.markdown("2. Solution Node - Step-by-step fix")
    st.markdown("3. Human Check Node - Auto-resolved or Escalate")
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
    confidence: str = Field(description="High, Medium or Low - how confident the agent is in this solution")

def get_chain():
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)
    parser = JsonOutputParser(pydantic_object=TicketSolution)
    prompt = PromptTemplate(
        template="""You are an ITSM Support Agent at HCLTech.
        First triage the ticket, then give step-by-step solution.
        If you are not confident about the solution, set needs_human to True and confidence to Low.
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
    confidence: str
    human_mode: str

def triage_node(state: TicketState):
    chain = get_chain()
    result = chain.invoke({"ticket": state["ticket"]})
    # Apply Human Mode chosen by user
    needs_human = result["needs_human"]
    if state["human_mode"] == "Always Ask Human Before Resolving":
        needs_human = True
    if state["human_mode"] == "Always Auto-Resolve (No Human)":
        needs_human = False
    return {
        "category": result["category"],
        "priority": result["priority"],
        "summary": result["summary"],
        "solution_steps": result["solution_steps"],
        "needs_human": needs_human,
        "confidence": result.get("confidence", "Medium"),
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

# --- MAIN UI - Always visible ---
st.subheader("Raise a Ticket")

examples = [
    "My password is not resetting, I am not able to login",
    "My laptop is very slow, Outlook is not opening",
    "My Outlook is showing error 0x8004010F, emails are not syncing",
    "I want to understand leave policy, how many casual leaves do I get?",
]

selected = st.selectbox("Try an example ticket:", ["-- Type your own below --"] + examples)
ticket_text = st.text_area("Describe your issue:", value="" if selected.startswith("--") else selected, height=100, placeholder="e.g. My VPN is not connecting...")

clicked = st.button("🚀 Resolve with AI Agent", type="primary")

if clicked:
    if not api_key:
        st.warning("Please paste your Groq API Key in the sidebar and press Enter, then click this button again.")
        st.stop()
    if not ticket_text.strip():
        st.error("Please enter a ticket.")
    else:
        st.session_state.final_status = None
        with st.spinner("Agent is working... Triage -> Solution -> Human Check..."):
            try:
                app = get_app()
                result = app.invoke({"ticket": ticket_text, "human_mode": human_mode})
                st.session_state.ticket_result = result
                # Set initial status based on agent decision
                if result["needs_human"]:
                    st.session_state.final_status = "PENDING HUMAN REVIEW"
                else:
                    st.session_state.final_status = "RESOLVED BY AI"
            except Exception as e:
                st.error(f"Agent error: {e}")
                st.info("Tip: Check if your Groq API Key is correct.")
                st.stop()

# --- RESULT SECTION ---
result = st.session_state.ticket_result

if result:
    st.markdown("---")
    st.subheader("Agent Result")

    # 1. BIG CLEAR RESOLUTION STATUS - This is what you asked for
    status = st.session_state.final_status or "PENDING HUMAN REVIEW"
    if status == "RESOLVED BY AI":
        st.success("✅ STATUS: RESOLVED - This ticket is resolved by AI. No human needed.")
    elif status == "ESCALATED TO HUMAN":
        st.error("🔴 STATUS: NOT RESOLVED - Escalated to Human Support Team.")
    elif status == "RESOLVED BY HUMAN":
        st.success("✅ STATUS: RESOLVED - Resolved by Human after review.")
    else:
        st.warning("🟡 STATUS: NOT RESOLVED YET - Waiting for Human Review.")

    # 2. Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Category", result["category"])
    with col2:
        st.metric("Priority", result["priority"])
    with col3:
        st.metric("Confidence", result.get("confidence", "Medium"))
    with col4:
        human_needed = "Yes" if result["needs_human"] else "No"
        st.metric("Needs Human?", human_needed)

    st.markdown(f"**Summary:** {result['summary']}")
    st.markdown("### Solution Steps")
    for i, step in enumerate(result["solution_steps"], 1):
        st.markdown(f"**{i}.** {step}")

    # 3. HUMAN ACTION - Choose what to do next
    st.markdown("### Human Action - What do you want to do?")
    st.markdown("You are the human reviewer. Choose one:")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("✅ Mark as Resolved", use_container_width=True):
            st.session_state.final_status = "RESOLVED BY HUMAN"
            st.rerun()
    with c2:
        if st.button("👤 Escalate to Human", use_container_width=True):
            st.session_state.final_status = "ESCALATED TO HUMAN"
            st.rerun()
    with c3:
        if st.button("🔄 Run Agent Again", use_container_width=True):
            st.session_state.ticket_result = None
            st.session_state.final_status = None
            st.rerun()

    # 4. Final status line again at bottom for clarity
    if st.session_state.final_status:
        st.markdown(f"**Final Status:** `{st.session_state.final_status}`")

    with st.expander("See Raw JSON (for interview / demo)"):
        st.json(result)
else:
    st.info("Enter a ticket above and click Resolve with AI Agent to see the result.")
