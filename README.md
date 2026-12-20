# J.A.R.V.I.S. — Personal AI Agent

A personal AI assistant powered by **Google Gemini** (`google-genai`), **FastAPI**, **SQLite** persistent memory, **PC system/vision tools**, **live web search**, and a **Voice + HUD Web Dashboard**.

## Features

- **Voice & HUD Web Dashboard**
  - Animated Arc Reactor status core (`standby`, `listening`, `thinking`, `tool_call`, `awaiting_approval`, `speaking`)
  - **Push-to-Talk** and hands-free **Wake Word** (`"jarvis"`) via browser speech recognition + TTS replies
  - **Gemini Multimodal Live Audio** (`/ws/live`) for real-time low-latency bidirectional voice streaming
  - **Live System Telemetry** (CPU, RAM, Disk) & **Screen Vision** preview
- **Persistent Long-Term Memory & Tasks (`SQLite + FTS5 + Gemini Embeddings`)**
  - Stores preferences, facts, projects, contacts, conversation history, and tasks across restarts
  - Hybrid semantic + full-text recall injected automatically into JARVIS's context
- **System, Web & Vision Tools**
  - `get_system_status`, `list_directory`, `read_text_file`, `write_text_file`, `run_shell_command`, `open_application_or_url`, `capture_screen`
  - `web_search` (DuckDuckGo) and `fetch_webpage`
  - `remember_fact`, `recall_memories`, `forget_memory`, `manage_tasks`
- **Configurable Safety Policy (`JARVIS_SAFETY_MODE`)**
  - `ask` (default): prompts for explicit **Approve / Deny** confirmation in the HUD before mutating files, opening apps, or running shell commands
  - `safe_only`: allows read-only, memory, vision, and web tools only
  - `auto`: allows JARVIS to execute all tools automatically

## Quick Start

1. Create a virtual environment and install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

2. Configure your Gemini API key:

   ```powershell
   Copy-Item .env.example .env
   # Edit .env and set GEMINI_API_KEY=...
   ```

3. Launch the JARVIS Web HUD & Voice Server:

   ```powershell
   jarvis serve
   ```

   Then open `http://127.0.0.1:8000` in Chrome or Edge.

4. Optional terminal chat mode:

   ```powershell
   jarvis chat
   ```

## Running Tests

```powershell
pytest
```
