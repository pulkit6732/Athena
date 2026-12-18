"""Target/version/environment attribution, independent of case and criterion identifiers."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .extractor import EMPIRICAL, PhysicalPage, VerbatimSpan

STOP = set('the a an and or of to for in with on at by from as is are was were this that model models system technology software core calculations version'.split())
# Generic article/maturity words cannot establish document-to-target relevance.
SCOPE_GENERIC = set('''assessed assessment target technology technologies device devices component components
subsystem subsystems system systems model models software tool tools method methods framework workflow
approach product products prototype prototypes final representative integrated practical application applications
new proposed development developed based use used using test tested testing validation validated demonstration
results report reports study studies version readiness level trl head'''.split())
# Capitalized words that describe rather than name a target (never distinguishing identifiers).
GENERIC_CAPS = set('''the a an and of for in on with to by from new final integrated coupled regional national statewide
preliminary digital hydrologic hydraulic groundwater surface water coastal estuarine river rivers creek lake bay island
islands basin basins county counties state states united north south east west northern southern eastern western upper
lower middle central greater model models modeling system systems tool tools method methods framework workflow approach
application applications implementation calibration simulation assessment evaluation development estimation analysis
comparison network networks map maps service software package version program data monitoring observation
usgs u.s. us'''.split())
# Non-veridical modality: plans/proposals/intentions describe work that has not happened,
# whatever the tense of the auxiliary ("was planned to be tested" is not a completed test).
NONVERIDICAL = re.compile(
    r'\b(?:was|were|is|are|be|been|had been|has been|have been)\s+(?:originally\s+|initially\s+)?'
    r'(?:planned|proposed|scheduled|intended|expected|projected|envisioned|slated|designed)\s+to\b|'
    r'\b(?:plans?|planned|proposals?|proposed|intent|intention|scheduled)\s+to\s+(?:be\s+)?'
    r'(?:test|validat|demonstrat|deploy|operat|qualif|build|built|implement|install|field)\w*|'
    r'\b(?:will|would|can|could|may|might|should)\s+(?:later\s+)?(?:be\s+)?'
    r'(?:tested|validated|demonstrated|deployed|operated|qualified|conducted|performed|used)\b|'
    r'\bto\s+be\s+(?:tested|validated|demonstrated|deployed|operated|qualified|conducted|performed|used)\b|'
    r'\bproposal to\b|\bnot yet\b|\bfuture work\b|\bnext phase\b|\bfollow-on phase\b|\bno empirical work\b', re.I)


def target_identifiers(description: str) -> set[str]:
    """Distinguishing names in the target description (case-preserving parse)."""
    found = set()
    for word in re.findall(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*", description):
        if word.lower() in GENERIC_CAPS or word.lower() in STOP:
            continue
        acronym = sum(ch.isupper() for ch in word) >= 2 or bool(re.search(r'[a-z][A-Z]', word))
        if acronym or word[0].isupper():
            found.add(word.lower())
    return found


def head_phrase(description: str) -> str:
    """Trailing descriptive noun phrase of the target, e.g. 'water-monitoring system'."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*", description)
    tail = []
    for word in reversed(words):
        if word[0].isupper() and word.lower() not in GENERIC_CAPS:
            break
        tail.insert(0, word.lower())
        if len(tail) == 3:
            break
    return ' '.join(tail[-2:]) if len(tail) >= 2 else ''


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z0-9]+", text.lower()) if w not in STOP]


def normalized(text: str) -> str:
    # Used for matching ONLY. Never used for evidence offsets or serialization.
    text = re.sub(r"[-\u00ad\ufffe]\s*\n\s*", "", text)
    return re.sub(r"\s+", " ", text.replace('\u00ad', '').replace('\ufffe', '')).lower()


@dataclass(frozen=True)
class ScopeRelation:
    relation: str
    attribution: float
    eligible: bool
    historical_calibration: bool
    actual_operation: bool
    component_loss: bool
    empirical: bool
    acceptance_outcome: str
    operational_integration: bool
    representative_demonstration: bool
    notes: str


class ScopeLedger:
    def __init__(self, case: dict, pages: tuple[PhysicalPage, ...], *, require_document_anchor: bool = False):
        # Legacy callers historically treat standalone snippets as pre-scoped.
        # The active neural pipeline explicitly enables document relevance checks.
        self.require_document_anchor = require_document_anchor
        self.target = case['assessment_target']['description']
        self.target_text = normalized(self.target)
        self.words = set(tokens(self.target))
        self.identifiers = target_identifiers(self.target)
        self.head = head_phrase(self.target)
        self._foreign = re.compile(r'\b([A-Z][A-Za-z0-9]+)\s+' + re.escape(self.head).replace(r'\ ', r'\s+'), re.I) \
            if self.identifiers and self.head else None
        self.environment = set(tokens(case.get('intended_environment', '')))
        self.coupled = bool(re.search(r'coupl|integrat', self.target_text))
        self.core = 'core' in self.target_text
        self.integrated_estimation_system = (case['assessment_target'].get('type') == 'system' and
                                            bool(re.search(r'regression|estimation', self.target_text)))
        self.assessed_software_product = (case['assessment_target'].get('type') != 'system' and
                                         bool(re.search(r'model|\bmaps?\b|software|workflow|\bprms\b|\bdsas\b', self.target_text)))
        self.acronyms = {w.lower() for w in re.findall(r'\b[A-Z][A-Z0-9]{1,}\b', self.target)}
        # In a coupling target, the named workflow (before "coupling") is not its parents.
        head = re.split(r'coupl|integrat', self.target, flags=re.I)[0]
        head_acronyms = {w.lower() for w in re.findall(r'\b[A-Z][A-Z0-9]{1,}\b', head)}
        ordered_acronyms = re.findall(r'\b[A-Z][A-Z0-9]{1,}\b', self.target)
        self.direct_acronyms = ((head_acronyms or {ordered_acronyms[0].lower()} if ordered_acronyms else set())
                                if self.coupled else self.acronyms)
        self.pages = {(p.document_id, p.physical_page): normalized(p.raw_text) for p in pages}
        self.page_words = {key: set(tokens(text)) for key, text in self.pages.items()}
        # Scope must be established from document content, never case metadata or a
        # different document. This is a conservative lexical guard, not semantic proof.
        anchors = self.words - SCOPE_GENERIC
        document_words = {}
        for key, words in self.page_words.items():
            document_words.setdefault(key[0], set()).update(words)
        document_text = {doc: ' '.join(t for (did, _), t in self.pages.items() if did == doc) for doc in document_words}
        def named_anchor(doc):
            return any(re.search(r'(?<![a-z0-9])' + r'[\s-]*'.join(map(re.escape, re.split(r'[\s-]+', name))) + r'(?![a-z0-9])', document_text[doc]) for name in self.identifiers)
        self.document_relevance = {
            doc: dict(eligible=bool(anchors & words) and (len(document_words) == 1 or not self.identifiers or named_anchor(doc)),
                      matched=sorted(anchors & words), anchors=sorted(anchors), named_anchor=named_anchor(doc))
            for doc, words in document_words.items()
        }
        self.span_text = {self.key(s): (getattr(s,'model_text',None) or normalized(s.raw_slice)) for p in pages for s in p.spans}
        text_of = lambda s: self.span_text[self.key(s)]
        self.live_pages = {key: bool(re.search(r'current stage|near.real.time|real.time|forecasted (?:peak|high.flow)|live observations', text)) for key,text in self.pages.items()}
        self.delivered_pages = {key: bool(re.search(r'available online|can be accessed|are available|(?:interactive|mapping|web) application (?:is|was|has been) (?:available|operational|deployed)|presents the current stage|second link connects', text)) for key,text in self.pages.items()}
        self.entries: dict[tuple, ScopeRelation] = {}
        for page in pages:
            for span in page.spans:
                self.entries[self.key(span)] = self._relate(span)
        # Software TRL analogy (D81): require a delivered implementation, example
        # inputs AND an executable input/output workflow, not just plans or source availability.
        eligible = [s for p in pages for s in p.spans if self[s].eligible and not s.is_bare_trl_assertion]
        delivered = [s for s in eligible if re.search(
            r'(?:is|was|has been) (?:implemented|developed)|implemented as.*software', text_of(s))]
        examples = [s for s in eligible if re.search(
            r'(?:includes?|provided|supplied|bundled|distributed|using|used).*\b(?:example|test|synthetic)\s+(?:data|datasets?|applications?|simulations?|problems?|basins?)', text_of(s))
            and not re.search(r'will (?:include|provide)|planned|proposed', text_of(s))]
        execution = [s for s in eligible if re.search(
            r'\bexecutes?\b|\bexecute the script\b|\brun the .*executable\b|\bwas run\b', text_of(s))
            and re.search(r'input|output|script|executable|simulation|files', text_of(s))]
        self.software_functional_exemplar = bool(delivered and examples and execution)
        self.software_analogy_sources = {
            'implementation': [self.key(s) for s in delivered[:3]],
            'example_inputs': [self.key(s) for s in examples[:3]],
            'execution': [self.key(s) for s in execution[:3]],
        }
        self.validated_model = any(self[s].empirical and re.search(r'calibrated|validated', text_of(s))
                                   and re.search(r'observ|measur|high.water|results|performance', text_of(s))
                                   for s in eligible)

    def foreign_target(self, raw: str) -> bool:
        """A differently named element of the same kind, with no mention of the target's name."""
        if self._foreign is None:
            return False
        text = re.sub(r'\s+', ' ', raw)
        low = text.lower()
        if any(re.search(r'(?<![a-z0-9])' + re.escape(i) + r'(?![a-z0-9])', low) for i in self.identifiers):
            return False
        for m in self._foreign.finditer(text):
            name = m.group(1)
            if name[0].isupper() and name.lower() not in GENERIC_CAPS and name.lower() not in self.identifiers:
                return True
        return False

    @staticmethod
    def key(span: VerbatimSpan) -> tuple:
        return span.document_id, span.physical_page, span.start_char, span.end_char

    def __getitem__(self, span: VerbatimSpan) -> ScopeRelation:
        return self.entries[self.key(span)]

    def _relate(self, span: VerbatimSpan) -> ScopeRelation:
        text = self.span_text[self.key(span)]
        words = set(tokens(text))
        page = self.pages[(span.document_id, span.physical_page)]
        direct = bool(self.direct_acronyms & words)
        overlap = len(self.words & words) / max(1, min(len(self.words), 5))
        page_overlap = len(self.words & self.page_words[(span.document_id, span.physical_page)]) / max(1, len(self.words))
        attribution = min(1., .3 + .6 * overlap + .25 * direct + .2 * page_overlap)
        relation, eligible, notes = 'target_context', True, 'Attributed through target and local report context.'
        if self.coupled and not direct:
            if (self.acronyms - self.direct_acronyms) & words and not re.search(r'coupl|link|integrat|output.*input', text):
                relation, eligible, notes = 'parent_only', False, 'Standalone parent model is not evidence of the coupled workflow.'
        if (self.assessed_software_product and re.search(r'\bdeployed\b|\boperated\b|\binstalled\b', text)
                and re.search(r'sensor|streamgage|gauge|instrument', text)
                and not re.search(r'\bmodel\b|software|\bmaps?\b|workflow|simulation', text)):
            relation, eligible, notes = 'other_element_operation', False, 'Field deployment of input-data instruments does not establish operation of the assessed software/model product.'
        if self.core and (re.search(r'forecast|\bbeta\b', text) or span.section_type == 'limitations_or_beta' and 'forecast' in page):
            # A general limitations header alone must not downgrade core calculations.
            relation, eligible, notes = 'other_feature', False, 'Forecasting/beta feature is outside the requested core calculation scope.'
        if re.search(r'not compatible with.*arc(?:gis)? pro|does not (?:run|work).*arc(?:gis)? pro', text):
            relation, eligible, notes = 'other_environment', False, 'ArcGIS Pro incompatibility is not a failure in the supported ArcGIS environment.'
        if re.search(r'\b\w+ and (?:\w+|others) \(\d{4}\) (?:reported|found|showed|demonstrated)', text):
            relation, eligible, notes = 'other_project', False, 'Results attributed to an independently cited study are not target validation.'
        if span.section_type == 'references_or_ack':
            relation, eligible, notes = 'background_reference', False, 'Bibliography/acknowledgment is not target test evidence.'
        historical = bool(re.search(r'calibrat|hindcast|historical|prefire|postfire', text))
        operation = bool(re.search(r'\bdeployed\b|\boperated\b|\brecorded\b|continuous(?:ly)? recording|collected.*(?:storm|hurricane)', text))
        loss = bool(re.search(r'destroyed|lost|loss|damaged', text) and re.search(r'sensor|gage|gauge|instrument', text))
        failed = bool(re.search(r'not satisfactory|unsatisfactory|failed|did not meet|not met', text))
        passed = bool(re.search(r'(?<!not )\bsatisfactory\b|\bpassed\b|\bmet (?:the |all )?(?:acceptance |evaluation )?criteria', text))
        overall_failure = failed and bool(re.search(r'failed all|overall.*(?:not satisfactory|unsatisfactory)|none.*criteria.*met', text))
        outcome = ('overall_failure' if overall_failure else 'mixed' if failed and passed else
                   'failed_metric' if failed else 'passed' if passed else 'unspecified')
        live_page = self.live_pages[(span.document_id,span.physical_page)]
        delivered_page = self.delivered_pages[(span.document_id,span.physical_page)]
        product = bool(re.search(r'\bmaps?\b|map librar|model|decision.support|monitoring system|workflow|application', text))
        hypothetical = bool(re.search(r'proposed|planned|will be (?:developed|linked|integrated)|could be (?:linked|integrated)', text))
        integrated = eligible and product and live_page and delivered_page and not hypothetical
        # Calibration/fitted statistics establish validation activity, not automatically a
        # representative model demonstration. Require a positive model-level adequacy
        # finding, an executed field-event hydraulic model, or an integrated test article.
        # A successful individual metric (or a calibration subset) is not such a finding.
        future_or_negated = bool(re.search(
            r'\bwill\b|\bwould\b|\bplanned\b|\bproposed\b|\bnot\b|\bnever\b|\buncalibrated\b|\bunsatisfactory\b', text))
        model_adequacy = bool(re.search(
            r'models? performance[^.;]{0,180}(?:assessed|considered|evaluated)[^.;]{0,35}\b(?:satisfactory|adequate|good)\b|'
            r'models?[^.;]{0,90}(?:assessed|considered)[^.;]{0,35}\bsatisfactory\b|'
            r'models?[^.;]{0,90}\bmet (?:satisfactory |the |all )?(?:evaluation |acceptance )?criteria', text))
        field_event_model = bool(re.search(r'hydraulic|\bhec.ras\b', text) and re.search(
            r'\bcalibrated\b[^.;]{0,100}(?:\bflood events?\b|observed high.water marks|recorded water.surface)|'
            r'\b(?:profiles|elevations)\b[^.;]{0,60}\bcomputed\b[^.;]{0,120}\bcalibrated\b', text))
        integrated_test = bool(re.search(r'integrated (?:model|prototype|system)|representative prototype|end.to.end', text)
                               and re.search(r'\btested\b|\bdemonstrated\b', text)
                               and re.search(r'results|measured|observed', text))
        demonstration = eligible and not future_or_negated and (model_adequacy or field_event_model or integrated_test)
        if self.require_document_anchor and not self.document_relevance[span.document_id]['eligible']:
            relation, eligible, attribution = 'unanchored_document', False, 0.
            notes = 'No distinguishing target term occurs in this document; report context cannot establish target scope.'
        return ScopeRelation(relation, attribution, eligible, historical, operation, loss,
                             bool(EMPIRICAL.search(text)), outcome, integrated, demonstration, notes)

    def serialize(self) -> list[dict]:
        return [dict(document_id=k[0], physical_page=k[1], start_char=k[2], end_char=k[3],
                     **asdict(value)) for k, value in self.entries.items()]
