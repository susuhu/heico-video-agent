import argparse
from pathlib import Path

from .io import assets, export_request


def main():
    parser = argparse.ArgumentParser(description='HeiCo-FOCUS single-question research handoff')
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('request', help='Export allowed inference fields from a local dataset')
    prep.add_argument('--id', required=True)
    prep.add_argument('--track', choices=['segment', 'procedure'], required=True)
    prep.add_argument('--split', choices=['train', 'test'], required=True)
    index = commands.add_parser('index', help='Build or validate a 2-fps index for the requested video')
    infer = commands.add_parser('run', help='Start from empty evidence and write a new run directory')
    infer.add_argument('--method', choices=['m5', 'uniform', 'aks'], required=True)
    infer.add_argument('--model', choices=['Qwen3.6-27B', 'Qwen3.5-9B'], default='Qwen3.6-27B')
    scoring = commands.add_parser('score', help='Join a saved prediction to its reference and score offline')
    scoring.add_argument('--split', choices=['train', 'test'], required=True)
    scoring.add_argument('--run', required=True, type=Path)
    for sub in (prep, index, infer, scoring):
        sub.add_argument('--assets', required=True, type=Path)
    for sub in (index, infer):
        sub.add_argument('--request', required=True, type=Path)
    for sub in (prep, infer, scoring):
        sub.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'request':
        export_request(assets(args.assets)['data'], args.track, args.split, args.id, args.output)
    elif args.command == 'score':
        from .score import score
        score(args)
    else:
        from .run import retrieval_command, run
        if args.command == 'index':
            retrieval_command('index', args.assets, args.request)
        else:
            run(args)


if __name__ == '__main__':
    main()
