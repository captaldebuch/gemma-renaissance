import gradio as gr
import os
import json
import tempfile
from generate_music import load_inference_model, generate_notation, notation_to_score, save_score_as_xml

# Global variables to hold model and tokenizer
model = None
tokenizer = None

def get_model():
    global model, tokenizer
    if model is None:
        model, tokenizer = load_inference_model()
    return model, tokenizer

def generate_wrapper(composer, title, transposition):
    try:
        m, t = get_model()
        prompt_metadata = {
            "composer": composer,
            "title": title,
            "transposition": int(transposition)
        }
        
        # 1. Generate the notation
        raw_output = generate_notation(m, t, prompt_metadata)
        
        # 2. Convert to music21 score
        score = notation_to_score(raw_output)
        
        # 3. Prepare temporary files for download
        temp_dir = tempfile.gettempdir()
        safe_title = title.replace(' ', '_') if title else "generated_piece"
        
        midi_path = os.path.join(temp_dir, f"{safe_title}.mid")
        xml_path = os.path.join(temp_dir, f"{safe_title}.xml")
        
        # Save files
        score.write('midi', fp=midi_path)
        save_score_as_xml(score, xml_path)
        
        # Collect generated files
        files = []
        for p in [midi_path, xml_path]:
            if os.path.exists(p):
                files.append(p)
        
        return raw_output, files
    except Exception as e:
        return f"Error during generation: {str(e)}", []

# Build the Interface
with gr.Blocks(title="Gemma-Renaissance Generator") as demo:
    gr.Markdown("# 🎵 Gemma-Renaissance Music Generator")
    gr.Markdown("Generate 15th-century style polyphonic duos.")
    
    with gr.Row():
        with gr.Column(scale=1):
            composer = gr.Dropdown(choices=["Josquin", "La Rue"], label="Composer Style", value="Josquin")
            title = gr.Textbox(label="Work Title", placeholder="e.g., Missa Nova - Benedictus")
            transposition = gr.Slider(minimum=-5, maximum=6, step=1, label="Transposition (semitones)", value=0)
            generate_btn = gr.Button("Generate Score", variant="primary")
            
        with gr.Column(scale=2):
            output_text = gr.Textbox(label="Generated Notation (PitchDuration)", lines=15)
            output_files = gr.File(label="Download MIDI & MusicXML", file_count="multiple")

    generate_btn.click(
        fn=generate_wrapper,
        inputs=[composer, title, transposition],
        outputs=[output_text, output_files]
    )

if __name__ == "__main__":
    demo.launch(share=False)
