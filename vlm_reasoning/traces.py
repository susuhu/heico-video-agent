"""Export prediction JSONL as readable text, preserving the complete model output."""
import argparse
import json
import sys
from pathlib import Path

def read_predictions(path):
    # Read a fixed snapshot, allowing a currently running job's unfinished last line.
    text = Path(path).read_text(encoding='utf-8')
    lines = text.splitlines()
    records = []
    seen = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1 and not text.endswith('\n'):
                print('Ignored an incomplete trailing record from the active run.', file=sys.stderr)
                break
            raise
        key = str(row['question_id'])
        if key in seen:
            raise ValueError(f'Duplicate question ID: {key}')
        seen.add(key)
        records.append(row)
    if not records:
        raise ValueError('No complete predictions found')
    return records


def format_trace(r):
    context = ''
    if r.get('dataset') == 'heico-focus':
        context = (
            f"Track: {r.get('track')} | Capability: {r.get('primary_capability')} | "
            f"Answer format: {r.get('answer_format')}\n"
            f"Window: {r.get('timestamp_start')} - {r.get('timestamp_end')}\n"
            f"Sampled frame times (s): {r.get('frame_timestamps_seconds')}\n"
            f"Thinking enabled: {r.get('thinking')} | Thinking complete: {r.get('thinking_complete')}\n"
        )
    return (
        f"{'=' * 72}\nQuestion {r.get('question_id')} | Video {r.get('video_id')}\n"
        f"Prediction: {r.get('prediction') or '[unparsed]'} | GT: {r.get('answer')} | Correct: {r.get('correct', '[not scored]')}\n"
        f"{context}Tokens: {r.get('generated_tokens')} | Token limit hit: {r.get('hit_token_limit')}\n\n"
        f"QUESTION\n{r.get('question', '')}\n\n"
        f"COMPLETE MODEL OUTPUT\n{r.get('raw_output', '')}\n\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', type=Path)
    p.add_argument('--question-id', help='Show only this question')
    p.add_argument('--output', type=Path, help='Write a new text file instead of stdout')
    args = p.parse_args()
    records = read_predictions(args.predictions)
    if args.question_id:
        records = [r for r in records if str(r.get('question_id')) == args.question_id]
    if not records:
        p.error('No matching predictions')
    text = ''.join(format_trace(r) for r in records)
    if args.output:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(text)
        print(args.output)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
