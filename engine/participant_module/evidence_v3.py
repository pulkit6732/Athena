"""Evidence ranking for Components B and C.

For every criterion we return up to three DISTINCT physical pages, the first carrying the
strongest verbatim empirical sentence (what was built/tested/demonstrated, where, result).
Front matter, tables of contents, reference lists and publishing boilerplate are never
evidence. Criterion text comes from the checklist; kind-specific exemplars implement the
organizer's analogy reading (decision D81) for models, software, workflows and data products.
"""
from __future__ import annotations
import re

from .extractor import TRL as TRL_LEVEL

PAGE_BOILERPLATE = re.compile(
    r'suggested citation|any use of trade, firm, or product names|for more information on the usgs|'
    r'although this information product|permission must be secured|isbn|issn|'
    r'u\.s\. department of the interior|library of congress|conversion factors|'
    r'abbreviations|datum\b.{0,40}\bvertical coordinate information', re.I)
SPAN_REJECT = re.compile(
    r'\.{4,}|(?:\s\d+){6,}\s*$|^\s*(?:figure|table|plate|appendix)\s+\d+[.\-]?\s*(?:map|graph|diagram|photograph|chart|showing)?|'
    r'scientific investigations report \d|open-file report \d|data release|doi\.org|https?://|'
    r'\bp\.\s*$|\bwritten commun|\boral commun|\baccessed \w+ \d', re.I)
CAPTION = re.compile(r'^\s*(?:\d+\s+)?(?:graphs?|maps?|diagrams?|photographs?|charts?|schematic|boxplots?|hydrographs?|scatterplots?|histograms?)\s+(?:showing|of|comparing|illustrating|depicting)\b|'
                     r'^\s*(?:locations?|map|graph|comparison|distribution|extent|photograph)\s+of\s+[^.]{0,120}(?:\b(?:19|20)\d{2}|\))\.?\s*$|'
                     r'(?:\b\d{1,2}\.\s+[A-Z][a-z]+[^.]{3,80}\s\d{1,3}\b.*){2,}', re.I)
PERFORMANCE = re.compile(r'error|nash|\bnse\b|rmse|root.mean|bias|differen|accura|calibrat|simulat|measured|observed|agree|perform|uncertaint|fit\b|r2|coefficient', re.I)
REGULATORY = re.compile(r'aquatic life|drinking.water|water.quality (?:standard|criteri)|\bmcl\b|\btmdl\b|designated use|impair|'
                        r'regulatory (?:standard|limit)|kdhe|\bepa\b|environmental protection agency|recreational.contact|'
                        r'(?:state|federal) (?:standard|criteri)|statistical threshold value', re.I)
# Quote-shape rules (found by a blinded audit of sampled first quotes, phase 7).
TRAILING_REF = re.compile(r'\b(?:figure|table|plate)\s+\d+[a-z]?\.?\s*$|\btable\s+\d+\.\s+[A-Z]|'
                          r'[A-Za-z,)]\s+\d{1,3}\s+\d{1,2}\.\s*$', re.I)  # list-of-figures entry: "... Mexico 17 4."
FINITE_VERB = re.compile(r'\b(?:is|are|was|were|has|have|had|can|could|may|might|will|would|shall|should|must|does|do|did|'
                         r'includes?|consists?|provides?|shows?|indicates?|uses?|requires?|computes?|simulates?|represents?|'
                         r'describes?|allows?|contains?|produces?|estimates?|relies|assumes?|applies|solves?)\b|\b[a-z]{3,}ed\b', re.I)
RUNNING_HEADER = re.compile(r'\d{1,3}\s+[A-Z][a-z]+(?:[ \-][A-Za-z][\w\-]*){2,}')
PRINCIPLE = re.compile(r'based on|physically based|equation|conservation|governing|theor|principle|law\b|mass balance|'
                       r'water balance|energy balance|continuity|momentum|darcy|manning|step.backwater|one-dimensional|two-dimensional|'
                       r'finite.difference|finite.element|regression|statistical (?:model|relation)|empirical relation|algorithm|'
                       r'computes|calculates|solves|simulates (?:the )?(?:flow|transport|processes)', re.I)
# An explicit standard the measured performance is judged against (C10).
STANDARD = re.compile(r'within (?:the |a |an )?(?:target|tolerance|criteri|goal|limit|accuracy|[0-9.]+)|less than|no more than|'
                      r'criteri|target|tolerance|acceptable|satisfactory|unsatisfactory|guideline|goal|threshold|'
                      r'\b(?:met|meets|did not meet|exceeded|fell within)\b|rated (?:as )?(?:good|very good|satisfactory)', re.I)
# Analogy of a laboratory/breadboard test for models and software (C04): controlled tests.
LEVEL4_SPECIFIC = re.compile(r'example (?:data|input|files?|problem)|test (?:data|problem|case|run)s?|synthetic|verif\w* (?:test|that the)|'
                             r'laborator|bench|sensitivity (?:analysis|test)|benchmark|hypothetical|idealized|prototype test', re.I)
AUTHOR_YEAR_LINE = re.compile(r'^[A-Z][A-Za-z\-\']+, [A-Z]\.(?:[A-Z]\.)*(?:,| and)', re.M)
RESULT_VERB = re.compile(r'\b(?:was|were|has been|have been)\s+(?:\w+\s+){0,2}(?:calibrat|validat|verif|test|compar|evaluat|appl|us|deploy|install|operat|develop|construct|collect|measur|survey|publish|provid|produc|demonstrat|incorporat|implement|map|simulat|achiev|record|retriev|releas)\w*|\b(?:calibrated|validated|verified|tested|compared|evaluated|deployed|installed|operated|measured|surveyed|published|produced|demonstrated|simulated|achieved|recorded|retrieved|released|reproduced|matched|showed|indicated)\b', re.I)
NUMBER = re.compile(r'\d')
BARE_TRL = re.compile(r'\b(?:trl|technology readiness level)\b', re.I)
FUTURE = re.compile(r'\b(?:will|would|could|should|may|might)\s+(?:be\s+)?\w+|\b(?:is|are|was|were)\s+(?:planned|proposed|scheduled|intended|expected)\s+to\b|\bfuture (?:work|studies|research)\b|\bnot yet\b', re.I)

# Analogy exemplars (D81). Generic: no case names, places or report numbers.
EXEMPLARS = {
    'level_1': ['The model is based on physical principles such as conservation of mass and energy and solves the governing flow equations.',
                'Previous studies and observations established the scientific basis for the method.'],
    'level_2': ['The purpose of this report is to describe the model developed to simulate conditions and how it is intended to be used by managers.',
                'The tool was designed to estimate flood levels so that the maps can be used for planning and emergency response.'],
    'level_3': ['Initial model results demonstrated that the method reproduces the key process.',
                'Analytical calculations and simulations showed the approach performs the critical function.'],
    'level_4': ['The software was run with example input data sets and the output was verified.',
                'The component was tested in the laboratory and the results were reported.'],
    'level_5': ['The model was calibrated by comparing simulated values with measured streamflow and water levels at streamgages.',
                'Simulated results were compared to observed data, and calibration performance was reported.'],
    'level_6': ['The calibrated model was validated against an independent period of observed data in the study area with good agreement.',
                'Differences between simulated and measured water-surface elevations during the flood were within acceptable limits.'],
    'level_7': ['The flood-inundation maps are available to the public through the USGS Flood Inundation Mapper website for use with real-time streamgage data and National Weather Service forecasts.',
                'The monitoring system was installed and operated in the field, collecting data continuously during the study period.',
                'The equations were incorporated into the web application so users can obtain estimates at ungaged sites.'],
    'level_8': ['The final release of the software was tested for compatibility and qualified against its requirements.',
                'Acceptance testing of the completed system verified that all requirements were met.'],
    'level_9': ['During the hurricane, sensors were deployed at hundreds of locations, recovered after the storm, and the data were published.',
                'The system has been used successfully in operations for several years.'],
    'requirements': ['Differences between simulated and measured water levels were within the target accuracy of 0.5 foot.',
                     'Model performance met the criteria for satisfactory calibration, with Nash-Sutcliffe efficiency greater than 0.5.'],
    'environment': ['The model was calibrated using data collected at streamgages during floods, and the model configuration and boundary conditions are described.',
                    'Field measurements were made under the stated conditions with the instrument configuration described.'],
    'target': ['This report describes the development and application of the assessed model for the study area.',
               'The study documents results obtained with the assessed technology itself.'],
    'unknown': [],
}
CUES = {
    'level_1': r'principle|equation|conservation|theory|based on|physically based|governing|previous (?:studies|investigations)',
    'level_2': r'purpose|objective|designed to|intended|developed to|used to (?:estimate|simulate|compute|map)|application|approach|concept',
    'level_3': r'result|simulat|demonstrat|analys|calculat|computed',
    'level_4': r'example|test (?:data|problem|case)|verif|laborator|bench|install',
    'level_5': r'calibrat|compar|observed|measured|simulated|validat',
    'level_6': r'validat|verif|calibrat|independent|observed|measured|high-water|flood of|event',
    'level_7': r'flood inundation mapper|inundation mapping (?:program|application|web)|web ?site|web application|web-based|streamstats|real-time|national weather service|ahps|forecast|operational|in operation|available (?:to the public|online|on the)|disseminat|were deployed|was deployed|were installed|was installed',
    'level_8': r'releas|compatib|qualif|accept|version|final',
    'level_9': r'deploy|operation|hurricane|storm|recovered|retrieved|published|mission|during',
    'requirements': r'within|criteria|criterion|target|acceptable|satisfactory|met|exceed|less than|tolerance|nash|nse|rmse|percent|accuracy',
    'environment': r'condition|configur|boundary|data collected|period|calibration period|setup|grid|mesh|resolution|domain',
    'target': r'this report|this study|the model|the maps|the system|the tool|developed|presented',
}
_CUES = {k: re.compile(v, re.I) for k, v in CUES.items()}


def page_class(text: str, index: int, total: int) -> str:
    t = text.strip()
    low = t.lower()
    if len(re.sub(r'\s', '', t)) < 60:
        return 'empty'
    lines = [l for l in t.splitlines() if l.strip()]
    if re.match(r'\s*(?:references(?: cited)?|bibliography|literature cited)\b', low) or \
            len(AUTHOR_YEAR_LINE.findall(t)) >= 5:
        return 'references'
    leaders = sum(bool(re.search(r'\.{4,}|\s\d{1,3}\s*$', l)) for l in lines)
    if lines and leaders / len(lines) > .45 and re.search(r'contents|figures|tables', low[:400]):
        return 'toc'
    if PAGE_BOILERPLATE.search(t) and index <= 4:
        return 'front'
    if index == 1 and total > 4:
        return 'cover'
    return 'body'


HYPOTHESES = {
    'level_1': 'The passage states scientific or engineering principles on which the method or model is based.',
    'level_2': 'The passage describes a practical application and how the technology is intended to work.',
    'level_3': 'The passage reports analytical or simulation results demonstrating a critical function.',
    'level_4': 'The passage reports that the method, software or component was tested with example or laboratory data and gives results.',
    'level_5': 'The passage reports that the model or method was calibrated or tested against measured field data.',
    'level_6': 'The passage reports that a representative model or prototype was validated or demonstrated against observations in the study area.',
    'level_7': 'The passage reports that the product or system was put into actual operational use, such as public web delivery, real-time forecasting or field operation.',
    'level_8': 'The passage reports that the final system or software release was completed and tested against its requirements.',
    'level_9': 'The passage reports that the system was used successfully in actual operations or deployment during a stated period.',
    'requirements': 'The passage compares measured or simulated performance with a stated criterion or target and says whether it was met.',
    'environment': 'The passage describes the test conditions, data period or configuration used to evaluate the technology.',
    'target': 'The passage reports results obtained with the assessed technology itself.',
}
STOPWORDS = set('the a an and or of to in for with by on at from as into its their this that model models system tool workflow'.split())


def target_words(description: str) -> set[str]:
    return {w for w in re.findall(r'[a-z][a-z\-]{2,}', description.lower()) if w not in STOPWORDS}


def trim_heading(raw_page: str, start: int, end: int) -> tuple[int, int]:
    """Drop leading running-header/section-heading lines from a verbatim span.

    A leading line is a heading when it is short and has no terminal punctuation. The result
    is still an exact substring of the page; only the start offset moves.
    """
    for _ in range(3):
        segment = raw_page[start:end]
        m = re.match(r'[ \t]*([^\r\n]{1,100})\r?\n', segment)
        if not m or re.search(r'[.:;,)]\s*$', m.group(1)) or end - (start + m.end()) < 45:
            break
        nxt = raw_page[start + m.end():end].lstrip()
        if not nxt or not re.match(r'[A-Z(“"]', nxt):
            break
        start = start + m.end() + (len(raw_page[start + m.end():end]) - len(raw_page[start + m.end():end].lstrip()))
    return start, end


def kind_quality(kind: str, text: str, base: float) -> float:
    """Criterion-specific adjustment of the generic empirical-sentence prior."""
    t = text.strip()
    if base <= 0 or len(t) < 20:
        return 0.
    if CAPTION.search(t) or TRAILING_REF.search(t):
        return 0.
    shape = 1.
    if not FINITE_VERB.search(t):
        shape *= .5  # noun-phrase caption or heading, not a statement
    if RUNNING_HEADER.match(t) or re.match(r'[a-z,;]', t):
        shape *= .4  # page header or mid-sentence fragment: weak stand-alone quotation
    if kind == 'level_1':
        # A principle statement must name a principle/method basis; otherwise it is scene-setting.
        cue = PRINCIPLE.search(t)
        return min(1., .3 + .5 * bool(cue) + .15 * bool(re.match(r'[A-Z(]', t) and re.search(r'[.)]$', t))) * shape * (1. if cue else .5)
    if kind == 'level_2':
        cue = _CUES[kind].search(t)
        return min(1., .35 + .35 * bool(cue) + .2 * bool(re.match(r'[A-Z(]', t) and re.search(r'[.)]$', t))) * shape
    base *= shape
    if kind == 'level_3' and not (NUMBER.search(t) or RESULT_VERB.search(t)):
        base *= .6  # proof of concept needs a result, not a description
    if kind == 'requirements':
        if (REGULATORY.search(t) or not PERFORMANCE.search(t) or not STANDARD.search(t) or not NUMBER.search(t)
                or re.search(r'\b(?:figure|table)\s+\d+\.?\s*$', t, re.I)):
            return 0.
    if kind == 'level_4' and not LEVEL4_SPECIFIC.search(t):
        base *= .5
    return base


def span_quality(text: str, target_words: set[str]) -> float:
    """Prior that a verbatim span is a self-contained empirical sentence (Component C)."""
    t = text.strip()
    if len(t) < 20 or SPAN_REJECT.search(t) or AUTHOR_YEAR_LINE.search(t):
        return 0.  # blank or near-empty text is never a quotation
    q = .25
    if RESULT_VERB.search(t):
        q += .3
    if NUMBER.search(t):
        q += .15
    if re.match(r'[A-Z(]', t) and re.search(r'[.)]$', t):
        q += .15
    words = set(re.findall(r'[a-z][a-z\-]+', t.lower()))
    if target_words and words & target_words:
        q += .15
    n = len(t)
    if n < 70:
        q -= .2
    if BARE_TRL.search(t):
        rest = TRL_LEVEL.sub('', t)
        # A readiness-level assertion is never evidence unless the sentence also reports a result.
        if not (NUMBER.search(rest) and RESULT_VERB.search(rest)):
            q = min(q, .05)
    if FUTURE.search(t):
        q -= .25
    return max(0., min(1., q))
