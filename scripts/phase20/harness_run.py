"""Phase-20 harness runner: a package directory on a folder of request files, with the decision inputs kept for retraining.

Run (pinned base): python harness_run.py PKG_DIR REQUESTS_DIR OUT_DIR [--shard I/N] [--vram-gb 8] [--changed-ids] [--only NAMES_FILE]
  --shard I/N     this process takes every N-th request (several processes can share one large GPU)
  --vram-gb G     caps this process's CUDA memory at G GiB, like the organizer's 8 GB card (torch per-process fraction)
  --changed-ids   loads a copy of the official checklist with every criterion ID and the version renamed (results are mapped back)
Resumable: a request whose OUT_DIR/<name>.json exists is skipped. Network: socket.connect raises inside load() and assess().
Per case it writes row (status, TRL, seconds, output issues, network attempts), result, diag (route, probabilities, ladder, stage head)
and features (the 32 readiness-profile values passed to the stage head, the 7 probe answers, the 4 stage log-probs).
"""
import argparse, copy, json, os, socket, sys, tempfile, time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

KIT = Path(__file__).resolve().parents[2]


def read(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read {p}: {e}')


@contextmanager
def network_blocked():
    original, calls = socket.socket.connect, []
    def denied(*a, **k):
        calls.append(1); raise RuntimeError('network prohibited')
    socket.socket.connect = denied
    try:
        yield calls
    finally:
        socket.socket.connect = original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pkg', type=Path); ap.add_argument('requests', type=Path); ap.add_argument('out', type=Path)
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--vram-gb', type=float, default=8.)
    ap.add_argument('--changed-ids', action='store_true'); ap.add_argument('--only', type=Path)
    ap.add_argument('--budget-ms', type=int, default=180000, help='time budget handed to the module (stress: less than the kit 180 s)')
    a = ap.parse_args()
    pkg = a.pkg.resolve()
    if not ((pkg / 'participant_module').is_dir() and (pkg / 'submission.json').is_file() and a.requests.is_dir()):
        raise SystemExit('bad PKG_DIR or REQUESTS_DIR')
    i, n = (int(x) for x in a.shard.split('/'))
    sys.path[:0] = [str(pkg), str(KIT / 'src')]
    import torch
    if torch.cuda.is_available() and a.vram_gb:
        torch.cuda.set_per_process_memory_fraction(min(1., a.vram_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    from apctt_contracts.pdf import local_worker_case
    from apctt_contracts.results import validate_result
    from apctt_contracts.config import Checklist
    import participant_module.athena_v3 as A
    from participant_module.adapter import AssessmentModule
    import participant_module
    assert Path(participant_module.__file__).resolve().is_relative_to(pkg), participant_module.__file__
    captured = {}
    vector = A.vector
    def recording_vector(prof):  # the stage head's 32 profile inputs, exactly as the engine computed them
        v = vector(prof); captured['profile_x'] = [round(float(x), 6) for x in v]; return v
    A.vector = recording_vector

    checklist = read(KIT / 'contracts/checklist.official.json')
    back = {}
    if a.changed_ids:
        checklist = copy.deepcopy(checklist); checklist['version'] = 'H20-CHANGED-CHECKLIST'
        for k, c in enumerate(checklist['criteria']):
            back[f'H20-Q{k + 1:02d}'] = c['criterion_id']; c['criterion_id'] = f'H20-Q{k + 1:02d}'
    cfg = dict(checklist=checklist, module=dict(settings=read(pkg / 'submission.json')['settings']), compute=dict(device='cuda:0', seed=42))
    mod = AssessmentModule()
    try:
        with network_blocked():
            mod.load(cfg, pkg / 'assets')
    except Exception as e:  # report the package's own load failure, then stop
        raise SystemExit(f'package load() failed: {type(e).__name__}: {e}')
    try:
        a.out.mkdir(parents=True, exist_ok=True)
        only = set(a.only.read_text(encoding='utf-8').split()) if a.only else None
    except OSError as e:
        raise SystemExit(f'cannot create {a.out} or read --only: {e}')
    reqs = [r for r in sorted(a.requests.glob('*.json')) if only is None or r.stem in only][i::n]
    for req in reqs:
        dest = a.out / f'{req.stem}.json'
        if dest.exists():
            continue
        body = read(req)
        if a.changed_ids:
            body['case']['checklist_version'] = checklist['version']
        captured.clear()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with tempfile.TemporaryDirectory() as scratch:
            case = local_worker_case(body['case'], Path(scratch) / 'documents')
            start = time.perf_counter()
            ctx = SimpleNamespace(run_id='9' * 32, seed=42, time_budget_ms=a.budget_ms, scratch_dir=Path(scratch),
                                  remaining_ms=lambda: max(0., a.budget_ms - (time.perf_counter() - start) * 1000))
            try:
                with network_blocked() as calls:
                    result = mod.assess(case, ctx)
                issues = validate_result(result, case=case, checklist=Checklist.model_validate(checklist))
                pol = mod.diagnostics.get('policy') or {}
                diag = {k: pol.get(k) for k in ('route', 'regime', 'distinct_words', 'probabilities', 'expected_component_a', 'ladder_action', 'ladder_peak',
                                                'readiness_head', 'evidence_judge', 'low_gate', 'profile_meta', 'stage_seconds')}
                rs = mod.diagnostics.get('retrieval_stats') or {}
                diag['scope'] = {k: rs.get(k) for k in ('domain_relevance', 'domain_top5', 'target_coverage')}
                # Per-criterion evidence features (kind, ladder status, top picks with NLI/quality/text) for offline status-rule studies.
                diag['criteria'] = {cid: {k: d.get(k) for k in ('kind', 'ladder_status', 'candidates')}
                                    for cid, d in (mod.diagnostics.get('criteria') or {}).items()}
                row = dict(name=req.stem, status=result['assessment_status'], predicted_trl=result['predicted_trl'], reason=result.get('abstention_reason'),
                           issues=len(issues), network_attempts=len(calls), seconds=round(time.perf_counter() - start, 2), error=None)
                if back:  # map renamed criterion IDs back so results compare with the official-ID run
                    result = dict(result, criterion_status={back.get(k, k): v for k, v in result['criterion_status'].items()})
            except Exception as e:  # recorded per case; the harness counts it as failed
                result, diag = None, None
                row = dict(name=req.stem, status='failed', predicted_trl=None, issues=None, seconds=round(time.perf_counter() - start, 2), error=f'{type(e).__name__}: {e}')
            mod.reset_case()
        if torch.cuda.is_available():  # kit budget: peak <= 7.0 GiB on the 8 GB card (weights + activations + overhead)
            row['peak_alloc_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            row['peak_reserved_gib'] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        hi = (diag or {}).get('readiness_head') or {}; lg = (diag or {}).get('low_gate') or {}
        features = dict(profile_x=captured.get('profile_x'), probes7=hi.get('answers'), mc4=lg.get('stage_log_probs'), layer_probs=hi.get('layer_probs'))
        tmp = dest.with_suffix('.tmp')
        try:
            tmp.write_text(json.dumps(dict(row=row, result=result, diag=diag, features=features), indent=1, default=str), encoding='utf-8'); tmp.replace(dest)
        except OSError as e:
            raise SystemExit(f'cannot write result for {req.stem}: {e}')
        print(row, flush=True)
    mod.close()


if __name__ == '__main__':
    main()
