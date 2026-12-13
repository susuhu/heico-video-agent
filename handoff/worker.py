"""Index or select for one sanitized request in the separate PeskaVLP environment."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from .io import assets, baseline_row, read, save
from vlm_reasoning.agent_tools import Request
from vlm_reasoning import retrieval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['index', 'select'])
    parser.add_argument('assets', type=Path)
    parser.add_argument('request', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    a = assets(args.assets)
    q = Request.from_json(read(args.request))
    encoder = retrieval.SurgicalEncoder(a['surgvlp'] / 'tests/config_peskavlp.py', a['peska'], 'cpu')
    if args.stage == 'index':
        retrieval.build_index(a['data'], q.video, a['index'], encoder, 2.0, 32)
        return
    opts = SimpleNamespace(index=a['index'], data=a['data'], frames=64, selection='aks',
                           aks_threshold=0.8, aks_depth=5, neighborhood_radius=2.0,
                           neighborhood_frames=8, split='supplied-request', tracks=[q.track])
    manifest = retrieval.make_selections(opts, [baseline_row(q)], encoder)
    if manifest['config']['candidate_fps'] != 2.0:
        raise ValueError('AKS-64 requires a 2-fps index')
    save(args.output, manifest)


if __name__ == '__main__':
    main()
