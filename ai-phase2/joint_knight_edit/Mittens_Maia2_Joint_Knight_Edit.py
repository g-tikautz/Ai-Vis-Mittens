"""Run inference-only Block 3 knight edits on the Knight Explorer’s early Blitz cohort."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
from importlib.resources import as_file, files
import json
from pathlib import Path
import re

import chess
import pandas as pd
import torch
from maia2 import inference, model
from maia2.utils import mirror_move


ROOT = Path('/tmp/maia-tendency')
CHECKPOINT = ROOT / 'models/blitz_model.pt'
EXPLORER = Path('/tmp/maia-narration-v4/Knight_Explorer_Presentation_v4.html')
CONDITIONS = {
    'baseline': 'Unedited',
    'g1_only': 'g1 replaced with mean of other 63 squares',
    'b1_only': 'b1 replaced with mean of other 63 squares',
    'joint_other63': 'Both squares replaced simultaneously with their own other-63 means',
    'joint_common62': 'Both squares replaced simultaneously with the same other-62 mean',
}
SOURCE_REPO = 'https://github.com/g-tikautz/Ai-Vis-Mittens/blob/ai-phase2-maia2-interp/ai-phase2'
SEED = 20261206
ARCHIVE_PREFIX = {
    'baseline': 'baseline', 'g1_only': 'g1_blend', 'b1_only': 'b1_blend',
}


def explorer_references():
    html = EXPLORER.read_text(encoding='utf-8-sig')
    story, mix = (json.loads(re.search(f'id="{name}-data">(.*?)</script>', html, re.S)[1])
                  for name in ('story', 'mix'))
    assert story['seed'] == SEED and story['layers'][3] == 'cnn_block3'
    assert mix['layers'][3] == 'cnn_block3' and mix['squares'] == 32
    code_index = mix['codes'].index(4 * 5**3)
    results = {}
    for key in ('start', 'early'):
        profile = story['cohorts'][key]
        mixed = mix['cohorts'][key]
        assert profile['n'] == mixed['n']
        above, _, _, nf3, nc3 = mixed['base']
        assert [above, nf3, nc3] == [profile['headToHead'], *profile['top']]
        references = {'baseline': (above, nf3, nc3, profile['base'], profile['base'], 0)}
        for condition, square in [('g1_only', chess.G1), ('b1_only', chess.B1)]:
            offset = (code_index * 32 + square) * 6
            above, to_nc3, nf3, nc3, r, l = mixed['data'][offset:offset+6]
            scores = profile['layers']['cnn_block3']['after'][4][square]
            references[condition] = (above, nf3, nc3, scores, [r/1000, l/1000], to_nc3)
        results[key] = references
    return story, results


def load_model():
    with as_file(files('maia2.configs').joinpath('maia2-training.yaml')) as config:
        settings = model.parse_args(config)
    net = model.MAIA2Model(len(model.get_all_possible_moves()), model.create_elo_dict(), settings)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model.load_model_state_dict(net, checkpoint['model_state_dict'])
    return net.eval()


def edit_vectors(value, condition):
    assert value.ndim == 4 and value.shape[-2:] == (8, 8)
    original_g1 = value[:, :, 0, 6]
    original_b1 = value[:, :, 0, 1]
    square_sum = value.sum(dim=(2, 3))
    edited = value.clone()
    if condition == 'joint_common62':
        shared = (square_sum - original_g1 - original_b1) / 62
        edited[:, :, 0, 6] = shared
        edited[:, :, 0, 1] = shared
    else:
        if condition in ('g1_only', 'joint_other63'):
            edited[:, :, 0, 6] = (square_sum - original_g1) / 63
        if condition in ('b1_only', 'joint_other63'):
            edited[:, :, 0, 1] = (square_sum - original_b1) / 63
    return edited


def check_edit_vectors():
    original = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8)
    g1, b1 = chess.G1, chess.B1
    joint = edit_vectors(original, 'joint_other63').flatten()
    shared = edit_vectors(original, 'joint_common62').flatten()
    values = list(range(64))
    for square in (g1, b1):
        expected = sum(values[:square] + values[square + 1:]) / 63
        assert abs(float(joint[square]) - expected) < 1e-5
        assert abs(float(shared[square]) - (sum(values) - g1 - b1) / 62) < 1e-5
    untouched = [square for square in values if square not in (g1, b1)]
    assert torch.equal(joint[untouched], original.flatten()[untouched])
    assert torch.equal(shared[untouched], original.flatten()[untouched])
    assert original.flatten().tolist() == values
    assert joint[g1] == edit_vectors(original, 'g1_only').flatten()[g1]
    assert joint[b1] == edit_vectors(original, 'b1_only').flatten()[b1]


@contextmanager
def block3_edit(net, condition):
    if condition == 'baseline':
        yield
        return
    handle = net.chess_cnn.layers[2].register_forward_hook(
        lambda _module, _inputs, value: edit_vectors(value, condition)
    )
    try:
        yield
    finally:
        handle.remove()


def load_positions(fallback):
    path = ROOT / 'positions.parquet'
    source = pd.read_parquet(path, columns=[
        'fen', 'game_id', 'ply', 'move', 'elo_self', 'elo_oppo', 'time_control_type',
    ])
    source = source.loc[source['time_control_type'].eq('blitz')].copy()
    if fallback:
        archive = pd.read_parquet(ROOT / 'architecture/cohort.parquet')
        selection = archive.loc[archive['time_control_type'].eq('blitz') & archive['band'].eq('1-3')]
        positions = selection[['game_id', 'ply']].merge(
            source, on=['game_id', 'ply'], how='left', validate='one_to_one', sort=False
        )
        assert len(positions) == 750
        assert positions['elo_self'].tolist() == selection['elo_self'].tolist()
        assert positions['elo_oppo'].tolist() == selection['elo_oppo'].tolist()
    else:
        # Same order of filtering, shuffling and deduplication as p2_04.get_cohorts.
        early = source.loc[source['ply'].between(1, 9)].copy()
        targets = tuple(chess.Move.from_uci(move) for move in ('g1f3', 'b1c3'))
        allowed = set()
        for fen in early['fen'].unique():
            board = chess.Board(fen)
            if board.turn == chess.BLACK:
                board = board.mirror()
            if all(move in board.legal_moves for move in targets):
                allowed.add(fen)
        positions = (early.loc[early['fen'].isin(allowed)].sample(frac=1, random_state=SEED)
                     .drop_duplicates('game_id').head(128))
        selection = positions
        assert len(positions) == 128
    assert positions['game_id'].is_unique
    assert not positions.isna().any().any()
    return selection, positions


def encode(frame, buckets, moves):
    items = [inference.preprocessing(row.fen, row.elo_self, row.elo_oppo, buckets, moves)
             for row in frame.itertuples(index=False)]
    boards, self_elo, opp_elo, legal = zip(*items)
    mask = torch.stack(legal).bool()
    assert mask[:, [moves['g1f3'], moves['b1c3']]].all()
    return torch.stack(boards), torch.tensor(self_elo), torch.tensor(opp_elo), mask


def run(net, condition, encoded, indices, batch_size):
    board, elo_self, elo_opp, legal = encoded
    pairs, tops = [], []
    with torch.inference_mode(), block3_edit(net, condition):
        for start in range(0, len(board), batch_size):
            sl = slice(start, start + batch_size)
            scores = net(board[sl], elo_self[sl], elo_opp[sl])[0]
            assert torch.isfinite(scores).all()
            pairs.append(scores[:, indices])
            tops.append(scores.masked_fill(~legal[sl], -torch.inf).argmax(dim=1))
    return torch.cat(pairs), torch.cat(tops)


def summarize(pairs, tops, indices, reverse):
    gap = pairs[:, 0].double() - pairs[:, 1].double()
    h2h = {'Nf3': int((gap > 0).sum()), 'Nc3': int((gap < 0).sum()), 'ties': int((gap == 0).sum())}
    counts = dict(sorted(Counter(reverse[int(index)] for index in tops).items()))
    nf3, nc3 = (int((tops == index).sum()) for index in indices)
    assert sum(h2h.values()) == sum(counts.values()) == len(tops)
    return {
        'positions': len(tops),
        'head_to_head': h2h,
        'top_legal': {'Nf3': nf3, 'Nc3': nc3, 'other': len(tops) - nf3 - nc3},
        'top_legal_counts_by_uci_mover_relative': counts,
        'mean_raw_logits': dict(zip(('Nf3', 'Nc3'), pairs.double().mean(0).tolist())),
        'mean_gap_Nf3_minus_Nc3': float(gap.mean()),
    }


def verify_archive(condition, selection, pairs, tops, indices):
    archived = pd.read_parquet(ROOT / 'architecture' / f'blitz_{ARCHIVE_PREFIX[condition]}.parquet')
    archived = archived.loc[selection.index]
    gaps = (pairs[:, 0] - pairs[:, 1]).numpy()
    error = float(abs(archived['gap'].to_numpy() - gaps).max())
    assert error < 1e-4, (condition, error)
    assert (archived['nf3'].to_numpy() == (tops == indices[0]).numpy()).all()
    assert (archived['nc3'].to_numpy() == (tops == indices[1]).numpy()).all()
    assert ((archived['gap'].to_numpy() > 0) == (gaps > 0)).all()
    assert ((archived['gap'].to_numpy() < 0) == (gaps < 0)).all()
    return {'archived_rows_matched': len(archived), 'max_abs_row_gap_error': error,
            'head_to_head_and_both_top_flags_match_every_row': True}


def verify_explorer(condition, summary, expected, before_above, above):
    expected_above, nf3, nc3, story_scores, mixed_scores, to_nc3 = expected
    assert summary['head_to_head']['Nf3'] == expected_above, (condition, summary)
    assert (summary['top_legal']['Nf3'], summary['top_legal']['Nc3']) == (nf3, nc3)
    assert int((before_above & ~above).sum()) == to_nc3
    scores = list(summary['mean_raw_logits'].values())
    story_errors = [a-b for a, b in zip(scores, story_scores)]
    mix_errors = [a-b for a, b in zip(scores, mixed_scores)]
    # p2_09 allowed 0.025 across edited runs with different batch shapes.
    # The archived single-board sweep and mixed sweep differ by rounding and small numerical shifts.
    tolerance = 1e-4 if condition == 'baseline' else 0.025
    assert max(map(abs, story_errors)) < tolerance, (condition, scores, story_scores)
    assert max(map(abs, mix_errors)) < tolerance, (condition, scores, mixed_scores)
    return {
        'Nf3_head_to_head_both_top_counts_and_flips_to_Nc3_match': True,
        'story_raw_logits_Nf3_Nc3': story_scores,
        'story_gap_Nf3_minus_Nc3': story_scores[0] - story_scores[1],
        'mix_raw_logits_Nf3_Nc3_rounded_in_archive': mixed_scores,
        'max_abs_raw_logit_error_vs_story': max(map(abs, story_errors)),
        'max_abs_raw_logit_error_vs_mix': max(map(abs, mix_errors)),
        'signed_gap_error_vs_story': story_errors[0] - story_errors[1],
        'per_logit_tolerance': tolerance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fallback-750', action='store_true', help='Use archived architecture-ablation cohort')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    fallback = args.fallback_750
    story, references = explorer_references()
    torch.set_num_threads(5)
    check_edit_vectors()
    moves, buckets, reverse = inference.prepare()
    indices = [moves['g1f3'], moves['b1c3']]
    net = load_model()
    starting = encode(pd.DataFrame([{'fen': chess.STARTING_FEN, 'elo_self': 1500, 'elo_oppo': 1500}]), buckets, moves)
    start_results = {}
    start_checks = {}
    for condition in CONDITIONS:
        pairs, tops = run(net, condition, starting, indices, args.batch_size)
        report = summarize(pairs, tops, indices, reverse)
        start_results[condition] = {
            'raw_logits': report['mean_raw_logits'],
            'gap_Nf3_minus_Nc3': report['mean_gap_Nf3_minus_Nc3'],
            'top_legal_uci': reverse[int(tops[0])],
            'top_legal_san': chess.Board().san(chess.Move.from_uci(reverse[int(tops[0])])),
        }
        if condition in references['start']:
            above = pairs[:, 0] > pairs[:, 1]
            if condition == 'baseline':
                start_before_above = above
            start_checks[condition] = verify_explorer(
                condition, report, references['start'][condition], start_before_above, above
            )
        print('start', condition, start_results[condition], flush=True)
    selection, positions = load_positions(fallback)
    human = Counter(mirror_move(row.move) if row.fen.split()[1] == 'b' else row.move
                    for row in positions.itertuples(index=False))
    if not fallback:
        assert [human['g1f3'], human['b1c3']] == story['cohorts']['early']['human']
    encoded = encode(positions, buckets, moves)
    cohort_results = {}
    cohort_checks = {}
    for condition in CONDITIONS:
        pairs, tops = run(net, condition, encoded, indices, args.batch_size)
        report = summarize(pairs, tops, indices, reverse)
        cohort_results[condition] = report
        if condition in ARCHIVE_PREFIX:
            if fallback:
                cohort_checks[condition] = verify_archive(condition, selection, pairs, tops, indices)
            else:
                above = pairs[:, 0] > pairs[:, 1]
                if condition == 'baseline':
                    cohort_before_above = above
                checks = verify_explorer(
                    condition, report, references['early'][condition], cohort_before_above, above
                )
                assert abs(checks['signed_gap_error_vs_story']) < 2e-5, (condition, checks)
                assert report['head_to_head']['ties'] == 0
                checks['mean_gap_tolerance'] = 2e-5
                cohort_checks[condition] = checks
        print('cohort', condition, report['head_to_head'], report['top_legal'],
              report['mean_gap_Nf3_minus_Nc3'], flush=True)
    membership_sha256 = hashlib.sha256(positions.to_csv(index=False).encode()).hexdigest()
    with CHECKPOINT.open('rb') as checkpoint_file:
        checkpoint_sha256 = hashlib.file_digest(checkpoint_file, 'sha256').hexdigest()
    assert checkpoint_sha256 == model._MODEL_ASSETS['blitz']['sha256']
    result = {
        'checkpoint': str(CHECKPOINT),
        'checkpoint_sha256': checkpoint_sha256,
        'torch_version': str(torch.__version__), 'maia2_version': version('maia2'),
        'device': 'cpu', 'batch_size': args.batch_size, 'torch_threads': 5,
        'mode': 'Inference only, eval mode, recorded ratings for cohort and 1500/1500 for start',
        'conditions': CONDITIONS,
        'intervention': 'Single forward hook on chess_cnn.layers[2] (Block 3 output). All replacement vectors use the unedited tensor. Run the remaining model to score the same legal moves.',
        'metric': 'Head-to-head uses raw move-logit comparison. Top legal move is the argmax after masking illegal moves; UCI uses mover-oriented coordinates. Gap is Nf3 minus Nc3.',
        'cohort': {
            'explorer_128_matched': not fallback,
            'description': ('Archived architecture-ablation fallback, 750 unique Blitz games, plies 1–3, seed 20261206' if fallback else 'Knight Explorer early cohort: 128 unique Blitz games, plies 1–9, seed 20261206'),
            'selection': (str(ROOT / 'architecture/cohort.parquet') if fallback else
                          SOURCE_REPO + '/p2_04_knight_explorer.py#L19-L33'),
            'positions': str(ROOT / 'positions.parquet'), 'seed': SEED,
            'human_target_counts': {'Nf3': human['g1f3'], 'Nc3': human['b1c3']},
            'ordered_positions_sha256': membership_sha256,
            'n': len(positions), 'results': cohort_results,
        },
        'starting_board': {'fen': chess.STARTING_FEN, 'rating_self': 1500, 'rating_opponent': 1500,
                           'results': start_results},
        'checks': {'edit_vector_math': 'passed', 'explorer_reference': str(EXPLORER),
                   'explorer_method_sources': [SOURCE_REPO + '/' + file for file in (
                       'p2_04_knight_explorer.py', 'p2_05_knight_story.py',
                       'p2_08_knight_counts.py', 'p2_09_knight_mixed.py')],
                   'starting_board_anchors': start_checks, 'cohort_anchors': cohort_checks},
    }
    output = Path(__file__).with_name('Mittens_Maia2_Joint_Knight_Edit_Results.json')
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(output, flush=True)


if __name__ == '__main__':
    main()
