"""
main.py — Streamlit UI
-----------------------
AI Meeting Intelligence System
Upload an audio file or paste transcript text → get a full meeting report.
"""

import sys
import os
import json
import tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from transcriber import transcribe_audio, format_transcript_for_llm
from analyzer import analyze_meeting, analyze_from_text
from report_generator import generate_markdown_report, generate_email_summary, save_all_reports

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Meeting Intelligence",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #1e1b4b 100%);
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 { color: #a78bfa; margin: 0; font-size: 2.2rem; }
    .main-header p  { color: #94a3b8; margin: 0.5rem 0 0 0; }

    .metric-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
    }
    .action-item-high   { border-left: 4px solid #ef4444; padding-left: 0.8rem; margin: 0.5rem 0; }
    .action-item-medium { border-left: 4px solid #f59e0b; padding-left: 0.8rem; margin: 0.5rem 0; }
    .action-item-low    { border-left: 4px solid #10b981; padding-left: 0.8rem; margin: 0.5rem 0; }

    .sentiment-positive { color: #10b981; font-weight: bold; }
    .sentiment-neutral  { color: #94a3b8; font-weight: bold; }
    .sentiment-tense    { color: #ef4444; font-weight: bold; }
    .sentiment-mixed    { color: #f59e0b; font-weight: bold; }

    div[data-testid="stSidebarContent"] { background: #0f172a; }
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #06b6d4);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: bold;
        width: 100%;
        padding: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🎙️ AI Meeting Intelligence</h1>
    <p>Upload your meeting audio or paste a transcript → Get instant summaries, action items & decisions</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    api_key = st.text_input("OpenAI API Key", type="password",
                            value=os.getenv("OPENAI_API_KEY", ""),
                            help="Your OpenAI API key. Stored only in session.")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    model = st.selectbox("GPT Model", ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"], index=0)
    language = st.selectbox("Audio Language", ["en", "es", "fr", "de", "hi", "ar"], index=0)

    st.markdown("---")
    st.markdown("### 📁 Output Location")
    reports_dir = Path(__file__).parent.parent / "data" / "reports"
    st.code(str(reports_dir), language=None)

    st.markdown("---")
    st.markdown("### ℹ️ How It Works")
    st.markdown("""
1. 🎙️ Upload audio **or** paste text
2. 🤖 Whisper transcribes the audio
3. 🧠 GPT-4o extracts insights
4. 📋 Download your full report
    """)

# ── Main Tabs ─────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["🎙️ Audio Upload", "📝 Paste Transcript", "📂 View Past Reports"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Audio Upload
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("#### Upload Meeting Recording")
    st.caption("Supports: MP3, MP4, WAV, M4A, WEBM, OGG")

    uploaded_file = st.file_uploader(
        "Drop your audio/video file here",
        type=["mp3", "mp4", "wav", "m4a", "webm", "ogg"],
        label_visibility="collapsed",
    )

    meeting_date = st.date_input("Meeting Date", value=datetime.today())

    if uploaded_file and st.button("🚀 Analyze Meeting", key="btn_audio"):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Please enter your OpenAI API key in the sidebar.")
        else:
            with st.spinner("Step 1/3 — Transcribing audio with Whisper..."):
                with tempfile.NamedTemporaryFile(
                    suffix=Path(uploaded_file.name).suffix, delete=False
                ) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                try:
                    transcript = transcribe_audio(tmp_path, language=language)
                    formatted = format_transcript_for_llm(transcript)
                    st.success(f"Transcribed {transcript['duration_seconds']}s of audio.")
                except Exception as e:
                    st.error(f"Transcription failed: {e}")
                    st.stop()
                finally:
                    os.unlink(tmp_path)

            with st.expander("📄 View Raw Transcript"):
                st.text(formatted)

            with st.spinner("Step 2/3 — Analyzing with GPT-4o..."):
                try:
                    analysis = analyze_meeting(formatted, model=model)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.stop()

            with st.spinner("Step 3/3 — Generating reports..."):
                file_stem = Path(uploaded_file.name).stem
                paths = save_all_reports(
                    analysis, file_stem,
                    meeting_date.strftime("%B %d, %Y")
                )

            _render_analysis(analysis, paths)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Paste Transcript
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### Paste Meeting Transcript or Notes")

    sample_text = """John: Let's get started. We need to decide on the Q2 marketing budget.
Sarah: I think we should increase digital spend by 30%. Our CPC dropped last quarter.
John: Agreed. Let's allocate an extra $15,000 to Google and Meta ads. Sarah, can you prepare the updated plan by Thursday?
Sarah: Sure, I'll have it ready by Thursday EOD.
Mike: What about the product launch we discussed? Are we still on for April 15?
John: Yes, April 15 is confirmed. Mike, please coordinate with the dev team to finalize the demo.
Mike: Will do. I'll set up a call with engineering by end of week.
Sarah: One concern - we still don't have pricing finalized for the enterprise tier.
John: Good point. That's a blocker. Can we schedule a separate call with finance this week?
Mike: I'll send out the invite today."""

    transcript_text = st.text_area(
        "Paste transcript here",
        value=sample_text,
        height=280,
        label_visibility="collapsed",
    )
    meeting_title_input = st.text_input("Meeting label (used for filename)", value="meeting")
    meeting_date2 = st.date_input("Meeting Date ", value=datetime.today())

    if st.button("🚀 Analyze Text", key="btn_text"):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Please enter your OpenAI API key in the sidebar.")
        elif not transcript_text.strip():
            st.warning("Please paste some transcript text.")
        else:
            with st.spinner("Analyzing with GPT-4o..."):
                try:
                    analysis = analyze_from_text(transcript_text)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.stop()

            with st.spinner("Saving reports..."):
                file_stem = meeting_title_input.strip().replace(" ", "_") or "meeting"
                paths = save_all_reports(
                    analysis, file_stem,
                    meeting_date2.strftime("%B %d, %Y")
                )

            _render_analysis(analysis, paths)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Past Reports
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### Past Meeting Reports")
    reports_dir = Path(__file__).parent.parent / "data" / "reports"
    report_files = sorted(reports_dir.glob("*.md"), reverse=True)

    if not report_files:
        st.info("No reports yet. Analyze a meeting to get started.")
    else:
        for rpt in report_files:
            with st.expander(f"📋 {rpt.stem}"):
                content = rpt.read_text(encoding="utf-8")
                st.markdown(content)
                st.download_button(
                    label="⬇️ Download",
                    data=content,
                    file_name=rpt.name,
                    mime="text/markdown",
                    key=f"dl_{rpt.stem}",
                )


# ─────────────────────────────────────────────────────────────────────────────
# Helper — Render Analysis Results
# ─────────────────────────────────────────────────────────────────────────────

def _render_analysis(analysis, paths: dict):
    """Render full analysis results in the Streamlit UI."""

    st.success("✅ Analysis Complete!")
    st.markdown(f"## 📋 {analysis.meeting_title}")

    # ── Metrics row ──
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Action Items", len(analysis.action_items))
    with col2:
        st.metric("Decisions Made", len(analysis.key_decisions))
    with col3:
        st.metric("Open Questions", len(analysis.open_questions))
    with col4:
        follow_up = "Yes ✅" if analysis.follow_up_recommended else "No ⏭️"
        st.metric("Follow-up Needed", follow_up)

    st.markdown("---")

    # ── Summary + Sentiment ──
    col_a, col_b = st.columns([2, 1])
    with col_a:
        st.markdown("### 📌 Executive Summary")
        st.info(analysis.executive_summary)
    with col_b:
        st.markdown("### 🎭 Meeting Sentiment")
        sentiment_colors = {
            "Positive": "🟢", "Neutral": "⚪", "Tense": "🔴", "Mixed": "🟡"
        }
        icon = sentiment_colors.get(analysis.meeting_sentiment, "⚪")
        st.markdown(f"### {icon} {analysis.meeting_sentiment}")
        st.caption(analysis.sentiment_reason)

    # ── Action Items ──
    st.markdown("### 🎯 Action Items")
    if analysis.action_items:
        for item in analysis.action_items:
            priority_color = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(item.priority, "⚪")
            st.markdown(
                f"{priority_color} **{item.task}**  \n"
                f"👤 {item.owner} &nbsp;|&nbsp; 📅 {item.deadline} &nbsp;|&nbsp; {item.priority} Priority"
            )
            st.divider()
    else:
        st.info("No explicit action items found.")

    # ── Decisions + Questions side by side ──
    col_d, col_q = st.columns(2)
    with col_d:
        st.markdown("### ✅ Key Decisions")
        for d in analysis.key_decisions:
            st.markdown(f"- {d}")
    with col_q:
        st.markdown("### ❓ Open Questions")
        for q in analysis.open_questions:
            st.markdown(f"- {q}")

    # ── Downloads ──
    st.markdown("---")
    st.markdown("### ⬇️ Download Reports")
    dl1, dl2, dl3 = st.columns(3)

    if "markdown" in paths:
        md_content = Path(paths["markdown"]).read_text(encoding="utf-8")
        dl1.download_button("📄 Markdown Report", md_content,
                            file_name=Path(paths["markdown"]).name,
                            mime="text/markdown")
    if "text" in paths:
        txt_content = Path(paths["text"]).read_text(encoding="utf-8")
        dl2.download_button("📧 Email Summary", txt_content,
                            file_name=Path(paths["text"]).name,
                            mime="text/plain")
    if "json" in paths:
        json_content = Path(paths["json"]).read_text(encoding="utf-8")
        dl3.download_button("🗂️ JSON Data", json_content,
                            file_name=Path(paths["json"]).name,
                            mime="application/json")
