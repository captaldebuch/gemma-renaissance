import os
import json
import music21
from tqdm import tqdm

def score_to_simple_text(score):
    """
    Converts a music21 score to a simple text format:
    Part1: PitchDur PitchDur | Part2: PitchDur ...
    Example: C41.0 R0.5 D40.5
    """
    parts_text = []
    for part in score.parts:
        notes = []
        for n in part.flatten().notesAndRests:
            if n.isRest:
                notes.append(f"R{n.duration.quarterLength}")
            else:
                notes.append(f"{n.pitch.nameWithOctave}{n.duration.quarterLength}")
        parts_text.append(" ".join(notes))
    return " | ".join(parts_text)

def score_to_midi_logic(score):
    logic = []
    for part in score.parts:
        part_notes = []
        for element in part.flatten().notes:
            if isinstance(element, music21.note.Note):
                part_notes.append({
                    "p": element.pitch.midi,
                    "d": float(element.duration.quarterLength),
                    "o": float(element.offset)
                })
            elif isinstance(element, music21.chord.Chord):
                for note in element:
                    part_notes.append({
                        "p": note.pitch.midi,
                        "d": float(element.duration.quarterLength),
                        "o": float(element.offset)
                    })
        logic.append(part_notes)
    return logic

def process_files(input_dirs, output_file):
    dataset = []
    transpositions = range(-5, 7)

    all_files = []
    for composer, input_dir in input_dirs.items():
        if os.path.exists(input_dir):
            for f in os.listdir(input_dir):
                if f.endswith('.krn'):
                    all_files.append((composer, os.path.join(input_dir, f)))

    print(f"Found {len(all_files)} Humdrum files to process.")

    for composer, file_path in tqdm(all_files):
        try:
            original_score = music21.converter.parse(file_path)
            work_title = os.path.basename(file_path).replace('.krn', '')
            
            for n in transpositions:
                score = original_score.transpose(n)
                metadata = {"composer": composer, "title": work_title, "transposition": n}
                midi_logic = score_to_midi_logic(score)
                notation = score_to_simple_text(score)
                
                entry = {
                    "metadata": metadata,
                    "midi_logic": midi_logic,
                    "notation": notation
                }
                dataset.append(entry)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    with open(output_file, 'w') as f:
        for entry in dataset:
            f.write(json.dumps(entry) + '\n')
    print(f"Saved {len(dataset)} entries to {output_file}")

if __name__ == "__main__":
    dirs = {
        "Josquin": "2635499/JLSDD/Josquin (secure)/KRN",
        "La Rue": "2635499/JLSDD/La Rue (secure)/KRN"
    }
    process_files(dirs, "processed_data/corpus.jsonl")
