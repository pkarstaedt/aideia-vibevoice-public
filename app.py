from flask import Flask, request, jsonify, abort, send_file
from functools import wraps
import argparse
import os
import re
import traceback
from typing import List, Tuple, Union, Dict, Any
import time
import torch
import copy
import glob
import uuid

from vibevoice.modular.modeling_vibevoice_streaming_inference import VibeVoiceStreamingForConditionalGenerationInference
from vibevoice.processor.vibevoice_streaming_processor import VibeVoiceStreamingProcessor
from transformers.utils import logging

from pydub import AudioSegment

logging.set_verbosity_info()
logger = logging.get_logger(__name__)

host = "127.0.0.1"
port = 5000

with open('api.key', 'r') as apikey:
    key=apikey.read().replace('\n', '')

model_path="microsoft/VibeVoice-Realtime-0.5B"
speaker_name="Emma"
device="cuda"
cfg_scale=1.5

output_dir = "generated"


class VoiceMapper:
    """Maps speaker names to voice file paths"""
    
    def __init__(self):
        self.setup_voice_presets()
        # for k, v in self.voice_presets.items():
        #     print(f"{k}: {v}")

    def setup_voice_presets(self):
        """Setup voice presets by scanning the voices directory."""
        voices_dir = os.path.join(os.path.dirname(__file__), "voices/streaming_model")
        
        # Check if voices directory exists
        if not os.path.exists(voices_dir):
            print(f"Warning: Voices directory not found at {voices_dir}")
            self.voice_presets = {}
            self.available_voices = {}
            return
        
        # Scan for all VOICE files in the voices directory
        self.voice_presets = {}
        
        # Get all .pt files in the voices directory
        pt_files = glob.glob(os.path.join(voices_dir, "**", "*.pt"), recursive=True)
        
        # Create dictionary with filename (without extension) as key
        for pt_file in pt_files:
            # key: filename without extension
            name = os.path.splitext(os.path.basename(pt_file))[0].lower()
            full_path = os.path.abspath(pt_file)
            self.voice_presets[name] = full_path
        
        # Sort the voice presets alphabetically by name for better UI
        self.voice_presets = dict(sorted(self.voice_presets.items()))
        
        # Filter out voices that don't exist (this is now redundant but kept for safety)
        self.available_voices = {
            name: path for name, path in self.voice_presets.items()
            if os.path.exists(path)
        }
        
        print(f"Found {len(self.available_voices)} voice files in {voices_dir}")
        print(f"Available voices: {', '.join(self.available_voices.keys())}")

    def get_voice_path(self, speaker_name: str) -> str:
        """Get voice file path for a given speaker name"""
        # First try exact match
        speaker_name = speaker_name.lower()
        if speaker_name in self.voice_presets:
            return self.voice_presets[speaker_name]
        
        # Try partial matching (case insensitive)
        matched_path = None
        for preset_name, path in self.voice_presets.items():
            if preset_name.lower() in speaker_name or speaker_name in preset_name.lower():
                if matched_path is not None:
                    raise ValueError(f"Multiple voice presets match the speaker name '{speaker_name}', please make the speaker_name more specific.")
                matched_path = path
        if matched_path is not None:
            return matched_path
        
        # Default to first voice if no match found
        default_voice = list(self.voice_presets.values())[0]
        print(f"Warning: No voice preset found for '{speaker_name}', using default voice: {default_voice}")
        return default_voice


# Normalize potential 'mpx' typo to 'mps'
if device.lower() == "mpx":
    print("Note: device 'mpx' detected, treating it as 'mps'.")
    device = "mps"

# Validate mps availability if requested
if device == "mps" and not torch.backends.mps.is_available():
    print("Warning: MPS not available. Falling back to CPU.")
    device = "cpu"

print(f"Using device: {device}")

# Initialize voice mapper
voice_mapper = VoiceMapper()

# more vibevoice stuff
print(f"Loading processor & model from {model_path}")
processor = VibeVoiceStreamingProcessor.from_pretrained(model_path)

# Decide dtype & attention implementation
if device == "mps":
    load_dtype = torch.float32  # MPS requires float32
    attn_impl_primary = "sdpa"  # flash_attention_2 not supported on MPS
elif device == "cuda":
    load_dtype = torch.bfloat16
    #attn_impl_primary = "flash_attention_2" doesnt build on windows for me...
    attn_impl_primary = "sdpa"
else:  # cpu
    load_dtype = torch.float32
    attn_impl_primary = "sdpa"
print(f"Using device: {device}, torch_dtype: {load_dtype}, attn_implementation: {attn_impl_primary}")
# Load model with device-specific logic
try:
    if device == "mps":
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=load_dtype,
            attn_implementation=attn_impl_primary,
            device_map=None,  # load then move
        )
        model.to("mps")
    elif device == "cuda":
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=load_dtype,
            device_map="cuda",
            attn_implementation=attn_impl_primary, #will be sdpa, see comment above
        )
    else:  # cpu
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=load_dtype,
            device_map="cpu",
            attn_implementation=attn_impl_primary,
        )
except Exception as e:
    if attn_impl_primary == 'flash_attention_2':
        print(f"[ERROR] : {type(e).__name__}: {e}")
        print(traceback.format_exc())
        print("Error loading the model. Trying to use SDPA. However, note that only flash_attention_2 has been fully tested, and using SDPA may result in lower audio quality.")
        model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            model_path,
            torch_dtype=load_dtype,
            device_map=(device if device in ("cuda", "cpu") else None),
            attn_implementation='sdpa'
        )
        if device == "mps":
            model.to("mps")
    else:
        raise e


model.eval()
model.set_ddpm_inference_steps(num_steps=5)

if hasattr(model.model, 'language_model'):
   print(f"Language model attention: {model.model.language_model.config._attn_implementation}")






app = Flask(__name__)

def require_appkey(view_function):
    @wraps(view_function)
    # the new, post-decoration function. Note *args and **kwargs here.
    def decorated_function(*args, **kwargs):
        with open('api.key', 'r') as apikey:
            key=apikey.read().replace('\n', '')
        #if request.args.get('key') and request.args.get('key') == key:
        if request.headers.get('x-api-key') and request.headers.get('x-api-key') == key:
            return view_function(*args, **kwargs)
        else:
            abort(401)
    return decorated_function

#model = start_vibevoice()

# Placeholder for the actual vibevoice API call
def generate_tts_mp3(text,speaker_name=speaker_name):
    """
    Initiates the generation of a TTS MP3 file and returns its URL.
    It assumes the model has been loaded
    """
    if not text:
        return None

    target_device = device if device != "cpu" else "cpu"
    voice_sample = voice_mapper.get_voice_path(speaker_name)
    print(f"Using voice preset for {speaker_name}: {voice_sample}")
    all_prefilled_outputs = torch.load(voice_sample, map_location=target_device, weights_only=False)

    full_script = text.replace("’", "'").replace('“', '"').replace('”', '"')
    inputs = processor.process_input_with_cached_prompt(
    text=full_script,
    cached_prompt=all_prefilled_outputs,
    padding=True,
    return_tensors="pt",
    return_attention_mask=True,
    )

    # Move tensors to target device
    for k, v in inputs.items():
        if torch.is_tensor(v):
            inputs[k] = v.to(target_device)

    print(f"Starting generation with cfg_scale: {cfg_scale}")

    
    # Generate audio
    start_time = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=None,
        cfg_scale=cfg_scale,
        tokenizer=processor.tokenizer,
        generation_config={'do_sample': False},
        verbose=True,
        all_prefilled_outputs=copy.deepcopy(all_prefilled_outputs) if all_prefilled_outputs is not None else None,
    )
    generation_time = time.time() - start_time
    print(f"Generation time: {generation_time:.2f} seconds")
    # Calculate audio duration and additional metrics
    if outputs.speech_outputs and outputs.speech_outputs[0] is not None:
        # Assuming 24kHz sample rate (common for speech synthesis)
        sample_rate = 24000
        audio_samples = outputs.speech_outputs[0].shape[-1] if len(outputs.speech_outputs[0].shape) > 0 else len(outputs.speech_outputs[0])
        audio_duration = audio_samples / sample_rate
        rtf = generation_time / audio_duration if audio_duration > 0 else float('inf')
        
        print(f"Generated audio duration: {audio_duration:.2f} seconds")
        print(f"RTF (Real Time Factor): {rtf:.2f}x")
    else:
        print("No audio output generated")

    # Calculate token metrics
    input_tokens = inputs['tts_text_ids'].shape[1]  # Number of input tokens
    output_tokens = outputs.sequences.shape[1]  # Total tokens (input + generated)
    generated_tokens = output_tokens - input_tokens - all_prefilled_outputs['tts_lm']['last_hidden_state'].size(1)
    
    print(f"Prefilling text tokens: {input_tokens}")
    print(f"Generated speech tokens: {generated_tokens}")
    print(f"Total tokens: {output_tokens}")

    # Save output (processor handles device internally)
    #txt_filename = #os.path.splitext(os.path.basename(txt_path))[0]
    txt_filename = str(uuid.uuid4())
    output_path = os.path.join(output_dir, f"{txt_filename}.wav")
    os.makedirs(output_dir, exist_ok=True)
    
    processor.save_audio(
        outputs.speech_outputs[0], # First (and only) batch item
        output_path=output_path,
    )
    
    
    print(f"Saved output to {output_path}")
    
    AudioSegment.from_wav(output_path).export(output_path.replace('wav','mp3'), format="mp3")
    
    #  delete originbal file
    os.remove(output_path)
    print(f"Converted output to mp3 and deleted original")
    
    # Print summary
    print("\n" + "="*50)
    print("GENERATION SUMMARY")
    print("="*50)
    print(f"Input: {text}")
    print(f"Output file: {output_path.replace('wav','mp3')}")
    print(f"Speaker names: {speaker_name}")
    print(f"Prefilling text tokens: {input_tokens}")
    print(f"Generated speech tokens: {generated_tokens}")
    print(f"Total tokens: {output_tokens}")
    print(f"Generation time: {generation_time:.2f} seconds")
    print(f"Audio duration: {audio_duration:.2f} seconds")
    print(f"RTF (Real Time Factor): {rtf:.2f}x")
    
    print("="*50)
    
    url = f"http://{host}:{port}/{output_dir}/{txt_filename}.mp3"
    
    return url

def require_appkey(view_function):
    @wraps(view_function)
    # the new, post-decoration function. Note *args and **kwargs here.
    def decorated_function(*args, **kwargs):

        #if request.args.get('key') and request.args.get('key') == key:
        if request.headers.get('x-api-key') and request.headers.get('x-api-key') == key:
            return view_function(*args, **kwargs)
        else:
            abort(401)
    return decorated_function


@app.route('/tts', methods=['POST'])
@require_appkey
def tts_endpoint():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' parameter"}), 400

    text_to_convert = data['text']
    if 'speaker' in data:
        mp3_url = generate_tts_mp3(text_to_convert, data['speaker'])
    else:
        mp3_url = generate_tts_mp3(text_to_convert)

    if mp3_url:
        return jsonify({"mp3_url": mp3_url}), 200
    else:
        return jsonify({"error": "Failed to generate TTS MP3"}), 500

@app.route("/generated/<file>", methods=['GET'])
#@pswauth.login_required
def file_download(file):
    output_path = os.path.join(output_dir, file)
    #path = 'generated/'+file
    return send_file(output_path, as_attachment=True)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=port, debug=False)
