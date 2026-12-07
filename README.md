🛠️ ResolveAI - Enterprise Support Agent
AI Agent that triages support tickets and gives step-by-step solutions.
Built for HCLTech Analyst - Generative AI (E1) role.

What it does
Ticket → Triage (Category + Priority) → Solution (3-5 steps) → Human Check (Auto-Resolved / Escalate)

Example: My password is not resetting → Password Reset | High | 5 steps | Auto-Resolved

Tech Stack
Python • LangChain • LangGraph • Groq (openai/gpt-oss-120b) • Pydantic • Streamlit

How to Run
pip install -r requirements.txt
streamlit run app.py
Paste Groq API Key in sidebar.

Live Demo
Deploy on Streamlit Cloud → Select repo → Main file: app.py → Add Secret: GROQ_API_KEY

Why Structured Output?
Agents need fixed JSON to auto-route tickets. Pydantic + JsonOutputParser ensures that.
