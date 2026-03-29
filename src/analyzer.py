"""
analyzer.py
-----------
Uses LangChain + GPT-4o to extract structured intelligence from a meeting transcript.

Extracts:
  - Executive summary (3-5 sentences)
  - Key decisions made
  - Action items (with owner and deadline if mentioned)
  - Open questions / blockers
  - Sentiment analysis (meeting tone)
  - Key topics discussed
  - Follow-up meeting recommendation
"""

import os
import json
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# ── Data models ────────────────────────────────────────────────────────────────

class ActionItem(BaseModel):
    task: str = Field(description="The specific task or action to be done")
    owner: str = Field(description="Person responsible. Use 'Unassigned' if not mentioned")
    deadline: str = Field(description="Deadline mentioned. Use 'Not specified' if not mentioned")
    priority: str = Field(description="Priority level: High / Medium / Low")


class MeetingAnalysis(BaseModel):
    meeting_title: str = Field(description="Short descriptive title for this meeting (5-8 words)")
    executive_summary: str = Field(description="3-5 sentence executive summary of the meeting")
    key_decisions: list[str] = Field(description="List of firm decisions made during the meeting")
    action_items: list[ActionItem] = Field(description="All action items extracted from the meeting")
    open_questions: list[str] = Field(description="Unresolved questions or blockers raised")
    topics_discussed: list[str] = Field(description="Main topics covered in the meeting")
    meeting_sentiment: str = Field(description="Overall meeting tone: Positive / Neutral / Tense / Mixed")
    sentiment_reason: str = Field(description="One sentence explaining the sentiment assessment")
    follow_up_recommended: bool = Field(description="Whether a follow-up meeting is recommended")
    follow_up_reason: str = Field(description="Why a follow-up is or isn't needed")
    participants_mentioned: list[str] = Field(description="Names of people mentioned or speaking in the transcript")


# ── Prompt ────────────────────────────────────────────────────────────────────

ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert meeting analyst and executive assistant.
Your job is to extract structured, actionable intelligence from meeting transcripts.

Rules:
- Be specific, not vague. "Discuss pricing" is bad. "John to send revised pricing deck by Friday" is good.
- If a name is not mentioned for an action item, mark owner as 'Unassigned'.
- Deadlines should be extracted verbatim from the transcript if mentioned.
- Keep the executive summary crisp — a busy CEO should understand it in 30 seconds.
- Sentiment should reflect the emotional tone of the meeting, not the outcomes.

{format_instructions}
"""),
    ("human", """Analyze this meeting transcript and extract all key information:

{transcript}
"""),
])


# ── Main analyzer ─────────────────────────────────────────────────────────────

def analyze_meeting(transcript_text: str, model: str = "gpt-4o") -> MeetingAnalysis:
    """
    Analyze a meeting transcript and return structured intelligence.

    Args:
        transcript_text: Formatted transcript string (from transcriber.format_transcript_for_llm)
        model: OpenAI model to use (default: gpt-4o)

    Returns:
        MeetingAnalysis pydantic object with all extracted fields
    """
    llm = ChatOpenAI(
        model=model,
        temperature=0.1,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    parser = PydanticOutputParser(pydantic_object=MeetingAnalysis)

    chain = ANALYSIS_PROMPT | llm | parser

    print(f"  Analyzing transcript with {model}...")

    result = chain.invoke({
        "transcript": transcript_text,
        "format_instructions": parser.get_format_instructions(),
    })

    return result


def analyze_from_text(raw_text: str) -> MeetingAnalysis:
    """
    Analyze meeting from raw pasted text (no audio file needed).
    Useful for text-based meeting notes or chat exports.
    """
    return analyze_meeting(raw_text)


def save_analysis(analysis: MeetingAnalysis, output_dir: Path, file_stem: str) -> Path:
    """Save the analysis result as JSON."""
    out_path = output_dir / f"{file_stem}_analysis.json"
    with open(out_path, "w") as f:
        json.dump(analysis.model_dump(), f, indent=2)
    print(f"  Analysis saved → {out_path}")
    return out_path
