"""Document-level readiness profile: interpretable linguistic signal families.

Each family is a generic TRL concept (operational delivery, field deployment, calibration
against observations, partial/failed calibration, software release, example-only runs, ...).
No case identifiers, report numbers or place names appear here. Signals are counted on the
report body (front/back matter after "References Cited" is excluded) so that cited literature
does not count as evidence about the assessed target.
"""
from __future__ import annotations
import math
import re

FAMILIES = dict(
    fim=r'flood inundation mapper|flood inundation mapping science|inundation mapping (?:program|web)|/fim\b|\bfim\b',
    nws=r'national weather service|\bnws\b|\bahps\b|advanced hydrologic prediction',
    realtime=r'real[- ]time|near real time',
    online=r'available (?:on|at|through|from) (?:the )?(?:usgs|internet|web|online)|web application|web-based|web portal|online',
    streamstats=r'streamstats',
    release=r'\bcran\b|comprehensive r archive|github|install(?:ation|ing|ed) (?:the |of the )?(?:package|software|tool|toolbar|add-in)|r package|software release|user guide|users? manual',
    compat=r'compatib',
    example=r'example (?:data|dataset|input|files?|problem)|test problem|synthetic (?:data|example)',
    deployed=r'\bdeploy(?:ed|ment|ments)\b',
    sensors=r'\bsensors?\b',
    event=r'hurricane|storm tide|storm-tide|nor.easter',
    calib=r'calibrat',
    valid=r'\bvalidat|\bverif',
    metric=r'nash[- ]sutcliffe|\bnse\b|\brmse\b|root[- ]mean[- ]square|coefficient of determination|\br2\b|percent bias|pbias',
    hwm=r'high[- ]water marks?',
    partial=r'could not be calibrated|not calibrated|unsatisfactory|inadequate|poorly|did not (?:perform|meet|reproduce)|not satisf|limited (?:validation|calibration|data)',
    pilot=r'\bpilot\b|preliminary|proof of concept|feasibility',
    scenario=r'scenario|future|climate change',
    survey=r'\bsurvey(?:s|ed|ing)?\b|campaign|multibeam|lidar|rtk',
    monitoring=r'monitor(?:ing|ed)',
    repeat=r'repeat(?:ed)? survey|annual survey|each year|seasonal survey',
    regression=r'regression',
    operational=r'\boperational\b|in operation',
    installed=r'\binstall(?:ed|ation)\b.{0,40}(?:gage|gauge|sensor|station|structure)',
)
_COMPILED = {k: re.compile(v) for k, v in FAMILIES.items()}

META = dict(
    system=None,
    desc_service=r'inundation[- ]map (?:application|service|system)|map (?:library|libraries)|linked to observations|forecast application|streamgage (?:application|service)|map service|map application|in streamstats|data[- ]delivery|warning system',
    desc_software=r'software|\bpackage\b|\btool\b|\bversion\b|\br package\b|calculations',
    desc_workflow=r'workflow|survey|monitoring|observ|mapping',
    desc_model=r'\bmodels?\b|simulation',
    desc_weak=r'pilot|comparison|diagnos|combination|potential|assessment tool|risk simulation',
    app_calibrated=r'^calibrated',
)
_META = {k: re.compile(v) if v else None for k, v in META.items()}
FEATURE_NAMES = tuple(FAMILIES) + tuple(META) + ('log_pages',)


def body_text(pages) -> str:
    out = []
    for i, page in enumerate(pages):
        m = re.search(r'(?im)^\s*references(?: cited)?\s*$', page)
        if m and i > 3:
            out.append(page[:m.start()])
            break
        out.append(page)
    return re.sub(r'\s+', ' ', ' '.join(out)).lower()


def profile(pages, case) -> dict:
    """Raw counts and metadata flags (no learned parameters)."""
    text = body_text(pages)
    counts = {k: len(rx.findall(text)) for k, rx in _COMPILED.items()}
    target = case['assessment_target']
    desc = target.get('description', '').lower()
    app = case.get('intended_application', '').lower()
    meta = {}
    for k, rx in _META.items():
        if k == 'system':
            meta[k] = float(target.get('type') == 'system')
        elif k == 'app_calibrated':
            meta[k] = float(bool(rx.search(app)))
        else:
            meta[k] = float(bool(rx.search(desc)))
    return dict(counts=counts, meta=meta, pages=len(pages), chars=len(text))


def vector(prof) -> list[float]:
    v = [math.log1p(prof['counts'][k]) for k in FAMILIES]
    v += [prof['meta'][k] for k in META]
    v.append(math.log(max(1, prof['pages'])))
    return v
