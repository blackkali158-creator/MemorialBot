import pyaudio
import wave
import os
import time

# Audio recording settings
FORMAT = pyaudio.paInt16  # 16-bit resolution
CHANNELS = 1              # Mono audio
RATE = 44100              # 44.1kHz sampling rate
DURATION = 9              # Record for 9 seconds
OUTPUT_FILE = "D:/aibot/SparkTTS/Input_audio/my_audio.wav"  # Output path
DEVICE_INDEX = 0          # Replace with your microphone's device index

# Simple English paragraph to speak (~9 seconds when spoken)
PARAGRAPH = "I am Ashutosh from Sangamner. I work as an AI and ML engineer in India."

def record_audio():
    print("Please speak the following paragraph (aim for ~9 seconds):")
    print(PARAGRAPH)
    print(f"Recording starts in 3 seconds... Get ready!")
    time.sleep(3)

    # Initialize PyAudio
    audio = pyaudio.PyAudio()
    stream = audio.open(format=FORMAT, channels=CHANNELS,
                        rate=RATE, input=True,
                        input_device_index=DEVICE_INDEX,
                        frames_per_buffer=1024)

    print("Recording...")
    frames = []

    # Record for DURATION seconds
    for _ in range(0, int(RATE / 1024 * DURATION)):
        data = stream.read(1024, exception_on_overflow=False)
        frames.append(data)

    print("Recording finished.")

    # Stop and close the stream
    stream.stop_stream()
    stream.close()
    audio.terminate()

    # Save the recorded audio as .wav
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with wave.open(OUTPUT_FILE, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))

    print(f"Audio saved as {OUTPUT_FILE}")

if __name__ == "__main__":
    record_audio()