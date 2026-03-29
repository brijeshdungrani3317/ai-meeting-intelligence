# 🎙️ AI Meeting Intelligence System

> Upload a meeting recording or paste a transcript → Get instant summaries, action items, decisions, and a professional report — in seconds.

Built by **Brijesh Dungrani** · AI Engineer & Data Scientist · Dallas, TX

---

## 🚀 What It Does

| Input | Output |
|---|---|
| Audio file (MP3, MP4, WAV, M4A) | Full transcript with timestamps |
| Transcript text (paste) | Executive summary |
| — | Action items with owner + deadline + priority |
| — | Key decisions made |
| — | Open questions & blockers |
| — | Meeting sentiment analysis |
| — | Downloadable Markdown, JSON & Email reports |

---

## 🏗️ Architecture

```
audio/text input
      │
      ▼
┌─────────────────┐
│  Whisper (STT)  │  ← OpenAI Whisper-1 model
│  transcriber.py │
└────────┬────────┘
         │ formatted transcript
         ▼
┌─────────────────┐
│  GPT-4o + LC    │  ← LangChain + Pydantic structured output
│  analyzer.py    │
└────────┬────────┘
         │ MeetingAnalysis object
         ▼
┌─────────────────┐
│ Report Generator│  ← Markdown / JSON / Email
│ report_gen.py   │
└────────┬────────┘
         │
         ▼
   data/reports/
```

---

## 📁 Project Structure

```
ai-meeting-intelligence/
├── app/
│   └── main.py              # Streamlit UI
├── src/
│   ├── transcriber.py       # OpenAI Whisper transcription
│   ├── analyzer.py          # LangChain + GPT-4o analysis
│   └── report_generator.py  # Report formatting (MD, JSON, TXT)
├── data/
│   ├── raw/                 # Drop your audio files here
│   ├── transcripts/         # Auto-saved transcript JSON
│   └── reports/             # Auto-saved reports
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/brijeshdungrani3317/ai-meeting-intelligence
cd ai-meeting-intelligence
pip install -r requirements.txt
```

### 2. Set API Key
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Run the App
```bash
streamlit run app/main.py
```

Open `http://localhost:8501` in your browser.

---

## 🧠 Tech Stack

| Layer | Technology |
|---|---|
| Speech-to-Text | OpenAI Whisper-1 |
| LLM | GPT-4o via LangChain |
| Output Parsing | Pydantic + LangChain OutputParser |
| UI | Streamlit |
| Storage | Local filesystem (data/) |

---

## 💡 Use Cases

- **Founders** — Never miss a decision or action item from investor calls
- **Sales teams** — Auto-document every client call
- **Project managers** — Instant standup & planning meeting summaries
- **HR teams** — Document interview notes and onboarding sessions
- **Consultants** — Deliver professional meeting summaries to clients instantly

---

## 🔮 Roadmap

- [ ] Speaker diarization (who said what)
- [ ] Slack / email auto-delivery of reports
- [ ] CRM integration (HubSpot, Salesforce)
- [ ] Multi-language support
- [ ] Calendar integration (auto-create follow-up events)

---

*Part of the AI Product Portfolio by Brijesh Dungrani*
