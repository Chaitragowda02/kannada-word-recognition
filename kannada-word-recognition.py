from RPLCD.i2c import CharLCD
import numpy as np
import onnxruntime as ort
import sounddevice as sd
from PIL import Image
import librosa
import cv2  # For resizing the spectrogram
import matplotlib.pyplot as plt
import os
import pyttsx3  # For text-to-speech
from collections import Counter

# Initialize the LCD (I2C address and other settings)
lcd = CharLCD('PCF8574', address=0x27, port=1, cols=16, rows=2)

# Initialize the TTS engine
engine = pyttsx3.init()

# Set the engine to use a female voice
voices = engine.getProperty('voices')
for voice in voices:
    if 'female' in voice.name.lower():
        engine.setProperty('voice', voice.id)
        break

# Define a dictionary for Kannada to English translation
translations = {
    'Aane': 'Elephant',
    'Ajji': 'Grandmother',
    'Bekku': 'Cat',
    'Dhaaraa': 'Stream',
    'Ili': 'Mouse',
    'Kappe': 'Frog',
    'Kivi': 'Ear',
    'Mara': 'Tree',
    'Oota': 'Meal',
    'Kannu': 'Eye'
}

# Function to record audio from the microphone
def record_audio(duration=1.48, fs=48000):
    print("Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    print("Recording complete.")
    return audio.flatten(), fs

# Function to remove silence from the audio
def remove_silence(audio, fs, top_db=20):
    trimmed_audio, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed_audio

# Function to generate spectrograms and save them
def generate_spectrogram(audio, fs=48000, N=4096, folder_path="/home/pi/Downloads", filename="audio_input.wav"):
    win_sizes = [240, 480, 720, 960, 1200, 1440, 1680, 1920]  # 8 spectrograms for 8 win_sizes
    spectrograms = []
    folder_path_stft = os.path.join(folder_path, "spectrograms")
    os.makedirs(folder_path_stft, exist_ok=True)

    for q, win_size in enumerate(win_sizes):
        hop_size = win_size // 2
        Y = librosa.stft(audio, n_fft=N, hop_length=hop_size, win_length=win_size)
        Y_magnitude = np.abs(Y)
        STFT_spec = 20 * np.log10(Y_magnitude + 1e-6)  # Apply log scale
        STFT_spec = STFT_spec[:N//2, :]  # Only take positive frequencies
        STFT_spec_resized = np.array(Image.fromarray(STFT_spec).resize((875, 656)))
        spectrograms.append(STFT_spec_resized)

        # Save spectrogram as image
        image_name = f'{os.path.basename(filename).split(".")[0]}_STFT({q}).png'
        full_file_path = os.path.join(folder_path_stft, image_name)

        plt.figure()
        plt.imshow(STFT_spec_resized, aspect='auto', origin='lower', cmap='viridis')
        plt.xticks(ticks=np.linspace(0, 875, num=10), labels=['100', '200', '300', '400', '500', '600', '700', '800', '900', '1000'])
        plt.yticks(ticks=np.linspace(0, 656, num=10), labels=['1000', '900', '800', '700', '600', '500', '400', '300', '200', '100'])
        #plt.colorbar()
        plt.savefig(full_file_path)
        plt.close()

    return np.array(spectrograms)

# Load the ONNX model
onnx_model_path = "/home/pi/Downloads/stft_model.onnx"  # Update this path if needed
ort_session = ort.InferenceSession(onnx_model_path, providers=['CPUExecutionProvider'])

# Function to run predictions
def predict_onnx(input_data):
    input_name = ort_session.get_inputs()[0].name
    outputs = ort_session.run(None, {input_name: input_data})
    return outputs[0]

# Function to display results on the LCD
def display_results(word, accuracy):
    lcd.clear()
    lcd.write_string(f"Word: {word}\n")
    #lcd.write_string(f"Acc: {accuracy:.2f}%")

# Function to provide spoken output
def speak_translation(word):
    if word in translations:
        translation = translations[word]
        engine.say(f"The word is {translation}")
        engine.runAndWait()

# Main process
def main():
    audio, fs = record_audio(duration=1.48)

    # Remove silence from the recorded audio
    voiced_audio = remove_silence(audio, fs)

    # Generate spectrograms from voiced audio
    spectrograms = generate_spectrogram(voiced_audio, fs)

    # List of words corresponding to the model's output indices
    words = ['Aane', 'Ajji', 'Bekku', 'Dhaaraa', 'Ili', 'Kappe', 'Kivi', 'Mara', 'Oota', 'Kannu']
    predictions_list = []

    # Process each spectrogram individually
    for spectrogram in spectrograms:
        # Prepare input data for ONNX model
        input_data = spectrogram[np.newaxis, np.newaxis, :, :]

        # Get predictions from ONNX model
        predictions = predict_onnx(input_data)
        predicted_index = np.argmax(predictions)
        predictions_list.append(words[predicted_index])

    # Find the most frequently predicted word
    most_common_word = Counter(predictions_list).most_common(1)[0][0]

    # Display results on LCD and print to console
    display_results(most_common_word, 100)  # Accuracy is not needed here
    print(f"Final Recognized Word: {most_common_word}")

    # Speak the English translation of the recognized word
    speak_translation(most_common_word)

if __name__ == "__main__":
    main()
