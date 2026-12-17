Zara/
│
├── main.py                  # Entry point that starts the assistant
├── requirements.txt         # Project dependencies
├── .env                     # Environment variables and secrets
├── .gitignore               # Files and folders to ignore in git
├── README.md                # Project overview and usage notes
│
├── config/                  # Holds configuration and personality data
│   └── zara.json     # Defines the assistant’s name, style, and system prompt
│
├── brain/                   # Core logic and thinking components
│   ├── assistant.py         # Main orchestrator that coordinates everything
│   ├── llm.py               # Handles communication with the language model
│   ├── conversation.py      # Manages the current chat history and flow
│   └── memory.py            # Handles longer-term memory and storage
│
├── voice/                   # Speech-related features
│   ├── listen.py            # Converts speech to text
│   ├── speak.py             # Converts text to speech
│   └── wake.py              # Detects the wake word
│
├── skills/                  # Individual abilities (add new skills by creating files here)
│   ├── __init__.py          # Makes the folder a package and can auto-load skills
│   ├── files.py             # File system operations
│   ├── browser.py           # Browser and web-related actions
│   ├── system.py            # System-level controls
│   └── code.py              # Running and working with code
│
├── frontend/                # Web interface files
│   ├── index.html           # Main page structure
│   ├── style.css            # Styling
│   └── app.js               # Frontend logic and interactivity
│
└── data/                    # Persistent storage
    └── zara.db              # Database file for memory and other data


# Project Rules for Claude

- **Production-Ready & Optimized:** Write clean, fast, low-latency, and well-structured code. Avoid bloated or unnecessary logic.
- **Bug & Error Free:** Double-check all imports, types, edge cases, and syntax before outputting code. Ensure every file runs cleanly without errors.
- **Always Read Mentioned Files:** Always read any file mentioned by the user before making decisions, answering questions, or writing code.
- **No Unapproved Changes:** Do not modify, delete, or refactor existing files unless explicitly asked in the user prompt. Only touch what is requested.