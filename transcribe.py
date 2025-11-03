import whisper

audio_path = "sample_audio.mp3"

print("loading model..........")
model = whisper.load_model("small")
print("model loaded successfully")

print("transcribing audio..........")
result = model.transcribe(audio_path)
print("transcription completed successfully")

print("Transcribed Text:")
print(result["text"])