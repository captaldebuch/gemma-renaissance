import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import music21
import tempfile
import re

# Configuration
BASE_MODEL_ID = "unsloth/gemma-4-E2B-it"
ADAPTER_PATH = "./gemma-music-lora/checkpoint-100" # Initial path, will change after retraining
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

def load_inference_model():
    print(f"Loading base model {BASE_MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True,
        device_map=DEVICE
    )
    
    if os.path.exists(ADAPTER_PATH):
        print(f"Loading LoRA adapter from {ADAPTER_PATH}...")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        try:
            model = model.merge_and_unload()
            print("Adapter merged for faster inference.")
        except Exception as e:
            print(f"Could not merge adapter: {e}")
    else:
        print("Warning: Adapter not found. Using base model for generation.")
    
    model.eval()
    return model, tokenizer

def generate_notation(model, tokenizer, prompt_metadata, max_new_tokens=1024):
    prompt = f"Metadata: {json.dumps(prompt_metadata)}\nMIDI Logic:"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    print("Generating (optimized)...")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

def notation_to_score(text):
    """
    Parses 'PitchDur PitchDur | PitchDur ...' back to music21.
    """
    try:
        if "Notation:" in text:
            content = text.split("Notation:")[1].strip()
        else:
            content = text
            
        score = music21.stream.Score()
        parts_text = content.split(" | ")
        
        for pt in parts_text:
            part = music21.stream.Part()
            tokens = pt.split()
            for token in tokens:
                # Split alpha-numeric (Pitch) from numeric (Duration)
                match = re.match(r"([A-Ga-g#\-R]+[0-9]*)([0-9.]+)", token)
                if match:
                    p_str, d_str = match.groups()
                    dur = float(d_str)
                    if p_str.startswith("R"):
                        n = music21.note.Rest(quarterLength=dur)
                    else:
                        n = music21.note.Note(p_str, quarterLength=dur)
                    part.append(n)
            score.insert(0, part)
        return score
    except Exception as e:
        print(f"Error parsing notation: {e}")
        # Return an empty score on failure
        return music21.stream.Score()

def save_score_as_xml(score, output_path):
    try:
        score.write('musicxml', fp=output_path)
    except Exception as e:
        print(f"Error saving MusicXML: {e}")

def score_to_abc(score):
    # As discussed, music21's ABC writer is restricted here.
    # We return the simplified notation as a fallback for the ABC tab.
    return "ABC format not available. Use 'Notation' tab or download MusicXML."
