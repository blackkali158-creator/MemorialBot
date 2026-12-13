import platform
import os
import torch
import soundfile as sf
import logging
from datetime import datetime
import gc
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_socketio import SocketIO
import json
import google.generativeai as genai
import glob
from gtts import gTTS
from cli.SparkTTS import SparkTTS

# Configure logging for Google SDK to suppress warnings
logging.getLogger('google').setLevel(logging.ERROR)

# Set PyTorch memory allocation config to reduce fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY")
if not app.config["SECRET_KEY"]:
    raise RuntimeError("Set FLASK_SECRET_KEY in the environment before starting the application.")
socketio = SocketIO(app)

DATASET_PATH = r"person_dataset"
AUDIO_PATH = r"Input_audio"
OUTPUT_PATH = r"output"

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY in the environment before starting the application.")
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel('gemini-flash-latest')

# Configure logging for TTS
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# GLOBAL MODEL: Load once at startup
tts_model = None
tts_device = None
MODEL_DIR = "pretrained_models/Spark-TTS-0.5B"
MODEL_INITIALIZED = False  # Prevent double init during reload

def init_global_tts_model():
    """Load SparkTTS model once at app startup."""
    global tts_model, tts_device, MODEL_INITIALIZED
    
    if MODEL_INITIALIZED:
        logging.info("Global TTS model already initialized, skipping")
        return
    
    # Enforce GPU
    if not torch.cuda.is_available():
        logging.error("GPU not available, cannot proceed with TTS")
        raise RuntimeError("GPU not available, required for TTS execution")
    
    tts_device = torch.device("cuda:0")
    logging.info(f"Initializing global TTS model on {tts_device}")
    
    # Clear GPU before first load
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    try:
        tts_model = SparkTTS(MODEL_DIR, tts_device)
        MODEL_INITIALIZED = True
        logging.info("Global TTS model initialized successfully")
        logging.info(f"After init - Allocated: {torch.cuda.memory_allocated()/1024**2:.2f}MB, Reserved: {torch.cuda.memory_reserved()/1024**2:.2f}MB")
    except Exception as e:
        logging.error(f"Failed to initialize global SparkTTS model: {e}")
        raise

# Initialize model at startup
init_global_tts_model()

def run_tts(text, device_id, save_dir, model_dir, prompt_speech_path, prompt_text, gender=None, pitch=None, speed=None):
    """Perform TTS inference using global model (no reloading)."""
    # Clear GPU memory before inference (keeps model loaded)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    logging.info("Cleared CUDA cache and synchronized before inference")
    logging.info(f"Before inference - Allocated: {torch.cuda.memory_allocated()/1024**2:.2f}MB, Reserved: {torch.cuda.memory_reserved()/1024**2:.2f}MB")

    logging.info(f"Using global model from: {model_dir}")
    logging.info(f"Saving audio to: {save_dir}")

    # Ensure the save directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Generate unique filename using timestamp
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    save_path = os.path.join(save_dir, f"{timestamp}.wav")

    logging.info("Starting inference with global model...")

    # Perform inference using global model
    try:
        with torch.no_grad():
            wav = tts_model.inference(
                text,
                prompt_speech_path,
                prompt_text=prompt_text,
                gender=gender,
                pitch=pitch,
                speed=speed
            )
        # Save audio
        sf.write(save_path, wav, samplerate=16000)
        logging.info(f"Audio saved at: {save_path}")
    except Exception as e:
        logging.error(f"Error during inference: {e}")
        raise
    finally:
        # Cleanup after inference (model stays loaded)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logging.info("Cleared CUDA cache and synchronized after inference")
        logging.info(f"After inference - Allocated: {torch.cuda.memory_allocated()/1024**2:.2f}MB, Reserved: {torch.cuda.memory_reserved()/1024**2:.2f}MB")

    return save_path

def load_person_data(file_name):
    file_path = os.path.join(DATASET_PATH, file_name)
    if not os.path.exists(file_path):
        return None
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_person_data(data, file_name):
    file_path = os.path.join(DATASET_PATH, file_name)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)

def get_person_list():
    if not os.path.exists(DATASET_PATH):
        return []
    return [f for f in os.listdir(DATASET_PATH) if f.endswith('.json')]

def create_prompt(person_data, question, language):
    traits = ", ".join(person_data["personality"]["traits"])
    speech = person_data["speech"]["style"]
    examples = "; ".join(person_data["speech"]["examples"])
    memories = "; ".join(person_data["memories"])
    routine = "; ".join(person_data["routine"])
    relationship = person_data["relationship"]["interactions"]
    cultural = "; ".join(person_data["cultural_context"]["habits"])
    audio_clip = person_data.get("audio_clip", {}).get("text", "No audio clip provided")
    
    return f"""
You are {person_data['name']}, a {person_data['gender']} aged {person_data['age']} with these traits: {traits}. 
Your speech style: {speech}, e.g., '{examples}'. 
Memories: {memories}. 
Routine: {routine}. 
Relationship with user: {relationship}. 
Cultural habits: {cultural}. 
Audio clip text: {audio_clip}. 
Respond to this question in {person_data['name']}'s style, using only {language}. Keep your response short, relevant, and concise, limited to a maximum of 2 lines: 
Question: {question}
"""

@app.route('/')
def landing():
    persons = get_person_list()
    return render_template('landing.html', persons=persons)

@app.route('/manage_person', methods=['GET', 'POST'])
def manage_person():
    persons = get_person_list()
    selected_person = request.args.get('person', '')
    person_data = load_person_data(selected_person) if selected_person else None
    
    if request.method == 'POST':
        data = request.form.to_dict()
        person_name = data.get('name', '').replace(' ', '_').lower()
        file_name = f"{person_name}.json"
        
        # Handle audio upload
        audio_clip = person_data.get('audio_clip', {}) if person_data else {}
        if 'audio' in request.files and request.files['audio'].filename:
            audio_file = request.files['audio']
            audio_filename = f"{person_name}_clip.{audio_file.filename.split('.')[-1]}"
            audio_path = os.path.join(AUDIO_PATH, audio_filename)
            audio_file.save(audio_path)
            audio_clip = {
                'filename': audio_filename,
                'text': data.get('audio_text', '')
            }
        
        # Structure data
        person_data = {
            "name": data.get('name', ''),
            "gender": data.get('gender', ''),
            "age": int(data.get('age', 65)),
            "personality": {
                "traits": data.get('traits', '').split(','),
                "tone": data.get('tone', '')
            },
            "speech": {
                "style": data.get('speech_style', ''),
                "examples": data.get('speech_examples', '').split(';')
            },
            "memories": data.get('memories', '').split(';'),
            "routine": data.get('routine', '').split(';'),
            "relationship": {
                "user": data.get('user_name', ''),
                "role": data.get('relationship_role', ''),
                "interactions": data.get('interactions', '')
            },
            "cultural_context": {
                "region": "Maharashtrian",
                "habits": data.get('cultural_habits', '').split(';')
            },
            "audio_clip": audio_clip
        }
        save_person_data(person_data, file_name)
        return jsonify({"status": "success", "message": f"Person {data['name']} saved.", "filename": file_name})
    
    return render_template('manage_person.html', persons=persons, person_data=person_data)

@app.route('/get_person_data')
def get_person_data():
    person = request.args.get('person', '')
    person_data = load_person_data(person) if person else None
    return jsonify({"person_data": person_data})

@app.route('/get_person_list')
def get_person_list_route():
    return jsonify(get_person_list())

@app.route('/delete_audio', methods=['POST'])
def delete_audio():
    data = request.get_json()
    filename = data.get('filename')
    file_path = os.path.join(AUDIO_PATH, filename)
    
    if os.path.exists(file_path):
        os.remove(file_path)
        
        # Update JSON to remove the audio clip
        for person_file in get_person_list():
            person_data = load_person_data(person_file)
            if person_data and person_data.get('audio_clip', {}).get('filename') == filename:
                person_data['audio_clip'] = {}
                save_person_data(person_data, person_file)
        
        return jsonify({"status": "success", "message": f"Audio {filename} deleted."})
    return jsonify({"status": "error", "message": f"Audio {filename} not found."})

@app.route('/chat')
def chat():
    persons = get_person_list()
    return render_template('chat.html', persons=persons)

@app.route('/audio_chat')
def audio_chat():
    persons = get_person_list()
    return render_template('audio_chat.html', persons=persons)
@socketio.on('send_text_message')
def handle_text_message(data):
    person_file = data['person']
    question = data['message']
    language = data.get('language', 'English')
    conversation_id = data.get('conversation_id', 0)
    person_data = load_person_data(person_file)
    
    if not person_data:
        socketio.emit('receive_text_message', {
            'message': 'Error: Person data not found.',
            'conversation_id': conversation_id
        })
        return
    
    prompt = create_prompt(person_data, question, language)
    
    try:
        response = gemini_model.generate_content(prompt)
        response_text = response.text

        socketio.emit('receive_text_message', {
            'message': response_text,
            'conversation_id': conversation_id
        })

    except Exception as e:
        socketio.emit('receive_text_message', {
            'message': f'Error: {e}',
            'conversation_id': conversation_id
        })
        return
    
    socketio.emit('text_stream_end', {'conversation_id': conversation_id})
@socketio.on('send_audio_message')
def handle_audio_message(data):
    person_file = data['person']
    question = data['message']
    message_id = data.get('message_id', 0)
    audio_mode = data.get('audio_mode', 'personal')
    conversation_id = data.get('conversation_id', 0)
    person_data = load_person_data(person_file)
    
    if not person_data:
        socketio.emit('receive_audio_message', {
            'message': 'Error: Person data not found.',
            'conversation_id': conversation_id
        })
        return
    
    prompt = create_prompt(person_data, question, 'English')

    try:
        response = gemini_model.generate_content(prompt)
        response_text = response.text

        socketio.emit('receive_audio_message', {
            'message': response_text,
            'conversation_id': conversation_id
        })

    except Exception as e:
        socketio.emit('receive_audio_message', {
            'message': f'Error: {e}',
            'conversation_id': conversation_id
        })
        return
    
    audio_url = None

    if audio_mode == 'simple':
        tld = 'co.in' if person_data['gender'] == 'Male' else 'com.au'
        tts = gTTS(text=response_text, lang='en', tld=tld)

        audio_filename = f"simple_{message_id}.mp3"
        audio_path = os.path.join(OUTPUT_PATH, audio_filename)

        tts.save(audio_path)
        audio_url = f"/output/{audio_filename}"

    elif audio_mode == 'personal' and person_data.get('audio_clip', {}).get('filename'):

        person_name = person_data['name'].replace(' ', '_').lower()
        save_dir = os.path.join(OUTPUT_PATH, f"{person_name}_{message_id}")

        prompt_speech_path = os.path.join(AUDIO_PATH, person_data['audio_clip']['filename'])
        prompt_text = person_data['audio_clip']['text']
        
        try:
            save_path = run_tts(
                text=response_text,
                device_id=0,
                save_dir=save_dir,
                model_dir=MODEL_DIR,
                prompt_speech_path=prompt_speech_path,
                prompt_text=prompt_text
            )

            audio_filename = os.path.basename(save_path)
            audio_url = f"/output/{person_name}_{message_id}/{audio_filename}"

        except Exception as e:
            logging.error(f"TTS failed: {e}")
            socketio.emit('receive_audio_message', {
                'message': f'Error generating audio: {e}',
                'conversation_id': conversation_id
            })
            return
    
    socketio.emit('audio_stream_end', {
        'audio_url': audio_url,
        'conversation_id': conversation_id
    })

@app.route('/person_dataset/<path:filename>')
def serve_person_file(filename):
    return send_from_directory(DATASET_PATH, filename)

@app.route('/Input_audio/<path:filename>')
def serve_audio_file(filename):
    return send_from_directory(AUDIO_PATH, filename)

@app.route('/output/<path:filename>')
def serve_output_audio(filename):
    return send_from_directory(OUTPUT_PATH, filename)

if __name__ == '__main__':
    os.makedirs(DATASET_PATH, exist_ok=True)
    os.makedirs(AUDIO_PATH, exist_ok=True)
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    socketio.run(app, debug=True, use_reloader=False)  # Disable auto-reload to prevent double init