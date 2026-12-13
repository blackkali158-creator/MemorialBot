# MemorialBot – AI-Powered Memorial Chatbot

MemorialBot is an AI-powered conversational application designed to preserve memories and provide interactive conversations using personal profiles and reference recordings.

## Features

- **AI Conversations:** Chat with an AI-powered assistant using Google Gemini.
- **Personal Profiles:** Create and manage individual person profiles.
- **Voice Generation:** Generate spoken responses using Spark-TTS.
- **Voice Cloning:** Explore voice cloning using reference audio recordings.
- **Speech Recording:** Record audio samples for voice-related functionality.
- **Web Interface:** Interact with the application through a Flask-based interface.

## Technology Stack

- Python
- Flask
- Google Gemini API
- Spark-TTS
- PyTorch
- CUDA
- HTML, CSS and JavaScript
- Ollama (for the separate Q&A demonstration)

## Project Structure

```text
MemorialBot/
│
├── cli/
├── sparktts/
│   ├── models/
│   ├── modules/
│   └── utils/
│
├── static/
├── templates/
├── final.py
├── interface.py
├── person_qa.py
├── Record_audio.py
├── webui.py
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

## Requirements

- Python environment
- NVIDIA GPU with compatible CUDA setup for Spark-TTS functionality
- Google Gemini API key
- Required Python dependencies
- Spark-TTS model files (obtained separately)

## Environment Configuration

Create a `.env` file in the project root and configure:

```env
GEMINI_API_KEY=your_gemini_api_key
FLASK_SECRET_KEY=your_random_secret
```

Never upload your actual `.env` file or API credentials to GitHub.

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MemorialBot
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment:

Windows:

```bash
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Configure environment variables and obtain the required model files separately.

## Running the Application

The main Flask application is located in `final.py`.

The project also contains separate scripts for voice interfaces, audio recording and Q&A demonstrations.

Check the individual scripts for their required configuration and startup instructions before running them.

## Model and Asset Information

Spark-TTS model weights are not included in this repository.

Obtain model files from their respective publishers and follow their licensing and usage conditions.

## Security Notice

- Do not commit API keys or passwords.
- Do not upload private recordings or personal datasets.
- Do not expose the development Flask server publicly without appropriate security configuration.

## License

This project includes an Apache License 2.0 license file. Third-party models and assets may have separate licensing terms.

---

**MemorialBot – Final Year Engineering Project**# MemorialBot – AI-Powered Memorial Chatbot

MemorialBot is an AI-powered conversational application designed to preserve memories and provide interactive conversations using personal profiles and reference recordings.

## Features

- **AI Conversations:** Chat with an AI-powered assistant using Google Gemini.
- **Personal Profiles:** Create and manage individual person profiles.
- **Voice Generation:** Generate spoken responses using Spark-TTS.
- **Voice Cloning:** Explore voice cloning using reference audio recordings.
- **Speech Recording:** Record audio samples for voice-related functionality.
- **Web Interface:** Interact with the application through a Flask-based interface.

## Technology Stack

- Python
- Flask
- Google Gemini API
- Spark-TTS
- PyTorch
- CUDA
- HTML, CSS and JavaScript
- Ollama (for the separate Q&A demonstration)

## Project Structure

```text
MemorialBot/
│
├── cli/
├── sparktts/
│   ├── models/
│   ├── modules/
│   └── utils/
│
├── static/
├── templates/
├── final.py
├── interface.py
├── person_qa.py
├── Record_audio.py
├── webui.py
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

## Requirements

- Python environment
- NVIDIA GPU with compatible CUDA setup for Spark-TTS functionality
- Google Gemini API key
- Required Python dependencies
- Spark-TTS model files (obtained separately)

## Environment Configuration

Create a `.env` file in the project root and configure:

```env
GEMINI_API_KEY=your_gemini_api_key
FLASK_SECRET_KEY=your_random_secret
```

Never upload your actual `.env` file or API credentials to GitHub.

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MemorialBot
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment:

Windows:

```bash
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Configure environment variables and obtain the required model files separately.

## Running the Application

The main Flask application is located in `final.py`.

The project also contains separate scripts for voice interfaces, audio recording and Q&A demonstrations.

Check the individual scripts for their required configuration and startup instructions before running them.

## Model and Asset Information

Spark-TTS model weights are not included in this repository.

Obtain model files from their respective publishers and follow their licensing and usage conditions.

## Security Notice

- Do not commit API keys or passwords.
- Do not upload private recordings or personal datasets.
- Do not expose the development Flask server publicly without appropriate security configuration.

## License

This project includes an Apache License 2.0 license file. Third-party models and assets may have separate licensing terms.

---

**MemorialBot – Final Year Engineering Project**# MemorialBot
Final year project (Memoria Bot)
