"""Evidence-coupled v2. All report rules are linguistic/domain rules, never case IDs.

Canonical model text is separate from untouched raw quote coordinates. Section/version/
parent/future guards veto evidence, not a learned positive metadata shortcut.
"""
from __future__ import annotations
import math,re
from pathlib import Path
from dataclasses import dataclass
from time import perf_counter
import torch
from torch.nn import functional as F
from .extractor import PhysicalPage,VerbatimSpan,index_page,EMPIRICAL,TRL
from .scope_ledger import ScopeLedger,normalized,tokens,STOP,NONVERIDICAL
from .retriever_verifier import NeuralScorer,RetrieverVerifier,BM25,criterion_kind
from .neural_head import EvidenceCoupledReadinessHead,ordinal_probabilities,coupled_distribution


def compact_scope(text:str,max_words:int=18)->str:
    words=re.findall(r"[\w]+(?:[-.][\w]+)*",normalized(text))
    words=list(dict.fromkeys(w for w in words if w not in STOP))
    # Preserve both the primary entity and trailing version/product qualifiers.
    if len(words)>max_words:
        left=(max_words+1)//2;words=words[:left]+words[-(max_words-left):]
    return ' '.join(words)


def criterion_hypothesis(description,target,environment):
    return f'{description} (Target: {compact_scope(target)}; Environment: {compact_scope(environment)})'


@dataclass(frozen=True)
class CanonicalSpan(VerbatimSpan):
    model_text:str=''


def canonical_pages(pages):
    output=[]
    for page in pages:
        raw=page.raw_text;skip=set()
        for match in re.finditer(r'[-\u00ad\ufffe]\s*\n\s*',raw):skip.update(range(match.start(),match.end()))
        chars=[];starts=[];ends=[]
        for i,ch in enumerate(raw):
            if i in skip or ch in '\ufffe\u00ad':continue
            if ch.isspace():
                if chars and chars[-1]==' ':ends[-1]=i+1
                elif chars:chars.append(' ');starts.append(i);ends.append(i+1)
            else:
                for lower in ch.lower():chars.append(lower);starts.append(i);ends.append(i+1)
        text=''.join(chars).rstrip();ranges=[];boundary=[0]
        for m in re.finditer(r'(?<=[.!?])\s+(?=[a-z0-9])',text):
            if not re.search(r'(?:u\.s\.|fig\.|eq\.|et al\.)$',text[max(0,m.start()-12):m.start()]):boundary.append(m.end())
        boundary.append(len(text))
        sentences=list(zip(boundary,boundary[1:]))
        for n,(lo,hi) in enumerate(sentences):
            while lo<hi and text[lo].isspace():lo+=1
            while hi>lo and text[hi-1].isspace():hi-=1
            ranges.append((lo,hi))
            if n+1<len(sentences):ranges.append((lo,sentences[n+1][1]))
            if hi-lo>300:
                words=list(re.finditer(r'\S+',text[lo:hi]))
                for w in range(0,len(words),22):
                    chunk=words[w:w+32]
                    if chunk:ranges.append((lo+chunk[0].start(),lo+chunk[-1].end()))
        spans=[];seen=set()
        for lo,hi in ranges:
            while hi>lo and text[hi-1].isspace():hi-=1
            if lo>=hi:continue
            a,b=starts[lo],ends[hi-1]
            if not 45<=b-a<=360 or (a,b) in seen:continue
            seen.add((a,b));t=text[lo:hi]
            section=next((s.section_type for s in reversed(page.spans) if s.start_char<=a),'methods_or_design')
            bare=bool(TRL.search(t)) and not bool(re.search(r'\bwas (?:tested|validated|deployed|qualified)|\bwere (?:tested|validated|deployed)|used successfully',t))
            spans.append(CanonicalSpan(page.document_id,page.physical_page,a,b,raw[a:b],bare,section,False,t))
        output.append(PhysicalPage(page.document_id,page.physical_page,raw,page.empty_or_scanned,tuple(spans)))
    return tuple(output)


# Kept back from every stage so the adapter can still return a contract-valid abstention before the worker is stopped (TIMEOUT = failed = 0).
DEADLINE_RESERVE_MS=8000


def check_deadline(context,stage):
    if context is not None and context.remaining_ms()<=DEADLINE_RESERVE_MS:raise TimeoutError('Assessment budget exhausted before '+stage)


class NeuralEvidenceEngine:
    def __init__(self,criteria,settings,asset_root=None,*,require_head=True):
        self.criteria=criteria;self.settings=settings;self.models=NeuralScorer(dict(settings,fast_tokenizer_json=True))
        if not self.models.encoder or not self.models.nli:raise RuntimeError('v2 requires both offline catalogue models; no silent fallback')
        self.top_k=4;self.encoder_batch_size=int(settings.get('encoder_batch_size',256));self.head=None
        self.nli_batch_size=int(settings.get('nli_batch_size',32))
        if self.nli_batch_size <= 0:raise ValueError('nli_batch_size must be positive')
        self.calibration=dict(ordinal_temperature=1.,criterion_threshold=.5);self.checkpoint_metadata={};self.context=None
        if require_head:
            root=Path(asset_root).resolve();path=(root/settings.get('neural_head','athena_readiness_head.pt')).resolve()
            if not path.is_relative_to(root):raise ValueError('Head must be inside asset_root')
            try:
                ck=torch.load(path,map_location='cpu',weights_only=True)
            except Exception as exc:  # required asset: the package load must fail, with a message naming it
                raise ValueError(f'cannot read the evidence head {path}: {exc}') from None
            if ck['format']!='athena-coupled-v2' or ck['feature_names']!=list(EvidenceCoupledReadinessHead.FEATURE_NAMES):raise ValueError('v2 feature/checkpoint contract mismatch')
            self.head=EvidenceCoupledReadinessHead(**ck['architecture']);self.head.load_state_dict(ck['state_dict']);self.head.eval()
            self.calibration.update(ck['calibration']);self.checkpoint_metadata=ck['provenance']

    def _embed(self,texts):
        tok,model=self.models.encoder;unique=list(dict.fromkeys(texts));positions={s:i for i,s in enumerate(unique)};vec=[]
        for start in range(0,len(unique),self.encoder_batch_size):
            check_deadline(self.context,'embedding batch')
            encoded=tok(unique[start:start+self.encoder_batch_size],padding=True,truncation=True,max_length=256,return_tensors='pt').to(self.models.device)
            check_deadline(self.context,'embedding forward')
            hidden=model(**encoded).last_hidden_state;mask=encoded['attention_mask'].unsqueeze(-1)
            vec.append(F.normalize(((hidden*mask).sum(1)/mask.sum(1).clamp_min(1)).float(),dim=-1).cpu())
            self.models.encoder_forward_calls+=1
        vectors=torch.cat(vec)
        return vectors[[positions[s] for s in texts]],len(unique)

    def _nli(self,premises,hypotheses):
        check_deadline(self.context,'contrastive NLI')
        tok,model=self.models.nli;pairs=list(dict.fromkeys(zip(premises,hypotheses)));pos={v:i for i,v in enumerate(pairs)}
        # Hypotheses are never silently truncated. Unreasonably large dynamic criteria
        # are rejected explicitly instead of pretending an erased criterion was tested.
        max_h=max(len(tok(h,add_special_tokens=False)['input_ids']) for h in set(hypotheses))
        if max_h+tok.num_special_tokens_to_add(pair=True)>=256:raise ValueError('Criterion hypothesis exceeds 256-token budget')
        # Bound the attention working set; the previous single padded batch OOMed
        # on a real phase-9 distractor case after the LLM had been loaded.
        label={str(v).lower():int(k) for k,v in model.config.id2label.items()}['entailment']
        probs=[]
        for start in range(0,len(pairs),self.nli_batch_size):
            check_deadline(self.context,'contrastive NLI batch')
            chunk=pairs[start:start+self.nli_batch_size]
            encoded=tok([p for p,h in chunk],[h for p,h in chunk],padding=True,truncation='only_first',max_length=256,return_tensors='pt').to(self.models.device)
            check_deadline(self.context,'NLI forward')
            probs.append(model(**encoded).logits.float().softmax(-1)[:,label].cpu())
            self.models.nli_forward_calls+=1
        flat=torch.cat(probs)
        return flat[[pos[p] for p in zip(premises,hypotheses)]],len(pairs)

    @staticmethod
    def _facts(span,page,ledger):
        t=span.model_text;scope=ledger[span]
        past=bool(re.search(r'\bwas\b|\bwere\b|\bhas been\b|\btested\b|\bvalidated\b|\bcalibrated\b|\bdemonstrated\b|\boperated\b|\brecorded\b|\bcompleted\b|\bqualified\b|\bha(?:s|ve) (?:produced|provided|delivered|issued|operated|run|served)\b',t))
        future=bool(re.search(r'\bwill\b|\bproposed\b|\bplanned\b|\bfuture\b|\bwould\b',t)) and not bool(re.search(r'\bwas\b|\bwere\b|\bhas been\b',t))
        # Retain completed facts before a separate future clause; do not read
        # modal/infinitive verbs as completed work.
        completed_t=t
        if NONVERIDICAL.search(t):
            completed=[]
            for clause in re.split(r'[.;]|\bbut\b|\bhowever\b',t):
                modal=NONVERIDICAL.search(clause)
                completed.append(clause[:modal.start()] if modal else clause)
            completed_t='; '.join(completed)
            past=bool(re.search(r'\b(?:tested|validated|calibrated|demonstrated|operated|recorded|completed|qualified|executed|run)\b',completed_t))
            future=not past
        never=bool(re.search(r'\bnever\b|\bnot (?:been |yet )?(?:built|tested|validated|qualified|used|demonstrated|performed)|\bno .{0,35}(?:occurred|exists|has occurred)|\bnot qualified\b|\bnot compatible\b|\bincompatible\b',t))
        failure=bool(re.search(r'failed all|none of .*criteria.*met|all .*requirements.*failed|not qualified|not meet|not met|never (?:used|tested|performed|occurred|entered|conducted|carried out|took place|operated|deployed)|not (?:built|tested|demonstrated)|\bno (?:successful |such )?(?:deployment|validation|tests?|demonstration|qualification)\b.{0,40}\b(?:occurred|performed|conducted|obtained)',t))
        never = never or bool(re.search(r'\bno (?:[\w-]+\s+){0,6}(?:was|were|has been)\s+(?:built|tested|demonstrated|validated|qualified|used)',t))
        hypothetical=(future or never)
        eligible=scope.eligible and span.section_type!='references_or_ack' and not span.is_bare_trl_assertion
        # Evidence about a differently named element of the same kind is not target evidence.
        if ledger.foreign_target(span.raw_slice):eligible=False
        if re.search(r'\b(?:unrelated|independent parent|only the .*parent|background literature|prior study)\b',t):eligible=False
        if re.search(r'\bparent\b',t):
            coupled_work=bool(re.search(r'\b(?:was|were|has been) (?:integrated|coupled)|integration (?:was|has been) (?:tested|demonstrated|validated)',t)) and not bool(re.search(r'do not|not (?:demonstrate|test|apply)|never',t))
            if not coupled_work:eligible=False
        if re.search(r'\bno (?:information|empirical results|completed empirical work|supporting tests)\b',t):eligible=False
        if re.search(r'\bonly\b.{0,40}\b(?:component|sensor)\b',t) and re.search(r'integrated system.*not (?:built|tested|demonstrated)',page):component_only=True
        else:component_only=False
        version=re.search(r'\bversion\s+([\w.]+)',ledger.target_text)
        if version and re.search(r'version\s+[\w.]+',t) and not re.search(r'\bversion\s+'+re.escape(version[1])+r'\b',t):eligible=False
        if version and re.search(r'all (?:reported )?results concern version',page) and re.search(r'(?:do not apply|not apply).*version\s*'+re.escape(version[1]),page):eligible=False
        metric=bool(re.search(r'\d',t));results=bool(re.search(r'results|output|error|accuracy|performance|criteria|requirements|record|calibrat|validat|compar|observ',t))
        explicit_demo=bool(re.search(r'\bprototype\b|representative model|integrated.*system',completed_t) and re.search(r'\bdemonstrated\b|\bvalidated\b',completed_t) and not hypothetical)
        # Finality is a test-article property, not a requirement to use the noun
        # "system". A substring such as conVERSION is never a software release.
        final_article=bool(re.search(r'\bfinal\b|\bproduction (?:unit|release|configuration)\b',t)) and not bool(re.search(r'near.final|nearly.{0,20}final|almost.final|close to.{0,15}final',t))
        qualification=bool((final_article or re.search(r'system was completed|\bversion\b|\bcompatibility\b',t)) and re.search(r'qualified|qualification|tested for compatibility|acceptance test',completed_t) and not hypothetical and not failure)
        actual_service=bool(re.search(r'\boperat\w*\b|\bproduction\b|\blive\b|\bmission\b|\bdeployed\b',t)) and not bool(re.search(r'\bsimulat\w*\b|\bhistorical\b|\bcalibrat\w*\b|\blaboratory\b',t))
        operation=bool(re.search(r'\bused\b|\boperated\b|\bdeployed\b|\brouted\b|\bsupplied\b|\bprovided\b',completed_t) and (final_article or re.search(r'mission|deployed|operated|used successfully',completed_t)) and not hypothetical)
        period=bool(re.search(r'\b\d+\s*(?:days?|months?|years?)\b|during (?:the )?(?:storm|hurricane)|\b(?:19|20)\d{2}\b',t))
        delivered=bool(re.search(r'record|deliver|output|collected|published|successful|accepted.*mission|meeting.{0,35}requirement|met.{0,35}requirement',t))
        model_target=bool(re.search(r'\bmodel\b|\bmodels\b|software|workflow|survey|mapping|regression|equations|analysis',ledger.target_text))
        period=period or bool(re.search(r'\b(?:19|20)\d{2}\b|during (?:the )?(?:storm|hurricane)',page))
        delivered=delivered or bool(re.search(r'recorded|data.*collected|data.*published',page))
        # Completed operational service in perfect tense ("has produced operational forecasts for the agency since 2020").
        ops_service=bool(re.search(r'\bha(?:s|ve) (?:produced|provided|delivered|issued|operated|run|served)\b|\bused operationally\b|\bin (?:routine |daily )?operational use\b',t)
                         and re.search(r'\boperational\b|\boperations?\b|\broutine\b',t) and period and not hypothetical and not failure)
        ops_period=ops_service and bool(re.search(r'\bsince (?:19|20)\d{2}\b|\b(?:over|for) (?:the (?:past|last) )?\d+ (?:years?|months?)\b|\b\d+ (?:years?|months?) of\b',t))
        monitoring_target=bool(re.search(r'sensor|monitoring|storm.tide|data.delivery|observing|instrument',ledger.target_text))
        final_mission=final_article or bool(re.search(r'\bmission\b',t)) or monitoring_target
        operation_guard=operation and final_mission and period and delivered and (not model_target or actual_service or bool(re.search(r'final.{0,70}(?:system|software|model).*used successfully|mission logs',t)))
        return dict(t=t,past=past,future=future,negative=never,failure=failure,eligible=eligible,metric=metric,results=results,
                    demo=explicit_demo,qualified=qualification,operation=operation_guard,component_only=component_only,
                    ops_service=ops_service,ops_period=ops_period)

    def _structural(self,kind,span,page,ledger,facts,legacy):
        t=facts['t'];scope=ledger[span];s=legacy[0]
        if kind in ('level_1','level_2'):
            if span.is_bare_trl_assertion:return 0.
            if kind=='level_1' and re.search(r'principle|conservation|equation|scientific|theor|physical.*basis',t):return .95
            if kind=='level_2' and re.search(r'concept|architecture|intended.*work|proposed.*application|practical application|working mechanism|\b(?:is|are) proposed (?:to|for|as)\b|\bproposed\b.{0,80}\bwill\b|envisioned|intended to',t):return .95
            # A sentence that only states principles (TRL 1) does not formulate an application or concept (TRL 2).
            if kind=='level_2' and re.search(r'principle|conservation|equation|scientific|theor|physical.*basis',t) and not re.search(r'appl|concept|design|architect|intend|propos|purpose|\bused? (?:to|for)\b|\bwould\b|\bwill\b|\bfor (?:the )?(?:monitor|measur|estimat|predict|detect|map)',t):return 0.
            return s if scope.eligible and span.section_type!='references_or_ack' else 0.
        if not facts['eligible']:return 0.
        if facts['future'] or (facts['negative'] and kind.startswith('level_')):return 0.
        if kind=='level_3' and re.search(r'analytical|proof.of.concept|critical function|preliminary.*calculation',t) and facts['past'] and (facts['results'] or facts['metric']):s=max(s,.97)
        if kind=='level_4' and re.search(r'laborator|breadboard|test harness|\bbench\b|unit cases|in vitro|controlled (?:synthetic|trial|input)',t) and re.search(r'tested|measured|results|executed|matched|output',t) and facts['past']:s=max(s,.97)
        if kind=='level_5':
            if re.search(r'laborator',t) and not re.search(r'simulat|representative|relevant|field|calibrat',t):return 0.
            if facts['past'] and re.search(r'validat|calibrat|tested',t) and re.search(r'simulat|representative|relevant|measured|observed',t):s=max(s,.93)
            # Calibrated or validated against observations, with a quantified error inside a stated target: strong relevant-environment evidence.
            if facts['past'] and re.search(r'calibrat|validat',t) and re.search(r'observ|measur',t) and facts['metric'] and re.search(r'\bwithin\b|\btarget\b|criteri|requirement',t):s=max(s,.96)
            if re.search(r'regression|surrogate|bayesian',ledger.target_text) and re.search(r'r2|r.squared|coefficient of determination|explained.{0,30}(?:variab|percent)',t) and re.search(r'\d',t):s=max(s,.93)
        if kind=='level_6':
            if facts['component_only']:return 0.
            if facts['demo'] and re.search(r'relevant|representative|environment',t) and not facts['failure']:s=max(s,.97)
            # Full spatial physical-model demonstrations against actual observations.
            if self.model_demo and re.search(r'\bmodel\b|\bsimulat|\bcalibrat|\bvalidat',t) and scope.empirical and not facts['failure']:s=max(s,.88)
            if self.partial_validation and not scope.representative_demonstration and not facts['demo']:s=0.
            if not (facts['demo'] or scope.representative_demonstration or self.model_demo):s=0.
        if kind=='level_7':
            if re.search(r'not (?:an? )?actual|not operational|no operational|only (?:simulated|laboratory)',t):return 0.
            portal = bool(((re.search(r'streamstats',ledger.target_text) and re.search(r'streamstats',t)) or (re.search(r'software|workflow|application|web|portal',ledger.target_text) and re.search(r'web.application|web.based tool',t))) and re.search(r'implemented|included|incorporat|integrat|access',t))
            if portal:s=max(s,.97)
            # D81: a validated model/data product delivered into a live service
            # is an operational implementation, not merely a hypothetical URL.
            if scope.operational_integration and ledger.validated_model:s=max(s,.98)
            monitoring = ledger.integrated_estimation_system and bool(re.search(r'monitor.*(?:deployed|operated|recorded)|continuous.*observ',t))
            software_use = bool(re.search(r'software|package|\btool\b|\bdsas\b',ledger.target_text) and (ledger.direct_acronyms & set(tokens(t))) and re.search(r'was used|were used|was applied|applied to|used to (?:analy|estimat|calcul)',t) and re.search(r'observed|measured|monitoring data|field data|study sites|samples|pesticide',t) and not re.search(r'example|synthetic|proposed|planned',page))
            if software_use:s=max(s,.92)
            if facts['ops_service']:s=max(s,.95)
            if not (facts['demo'] and re.search(r'actual operational|actual.*environment|near.final|close to the final|operational environment',t) or portal or monitoring or software_use or (scope.operational_integration and ledger.validated_model) or self.field_workflow or facts['ops_service']):s=0.
            if facts['demo'] and re.search(r'actual operational|actual.*environment|near.final|close to the final|operational environment',t):s=max(s,.98)
            if self.field_workflow and re.search(r'survey|mapping|campaign|collected|acquired|installed|constructed|deployed',t) and facts['past'] and scope.empirical:s=max(s,.9)
            if not (re.search(r'operat\w*|actual|field|application|streamstats|web|survey|deployed|monitor',t) or software_use):s=0.
        if kind=='level_8':
            if not facts['qualified']:return 0.
            s=max(s,.98)
        if kind=='level_9':
            if not (facts['operation'] or facts['ops_period']):return 0.  # operational service needs a stated duration for TRL 9
            s=max(s,.98)
        if kind=='requirements':
            if not (re.search(r'criteria|requirement|acceptance|threshold',t) and re.search(r'met|passed|failed|below|above|exceeded',t) and (facts['metric'] or re.search(r'measured|performance|error',t))):return 0.
            s=max(s,.98)
        if kind=='environment' and re.search(r'prototype|breadboard|final.*system|component',t) and re.search(r'environment|laboratory|field|simulation|conditions|configuration',t) and facts['past']:s=max(s,.94)
        if kind=='target':
            if not facts['past'] or not scope.empirical or re.search(r'not been built|not built|never tested|never performed|has not been built',t):return 0.
            s=max(s,.91 if scope.attribution>=.5 else s)
        return s

    @torch.inference_mode()
    def features(self,pages,case,context=None):
        self.context=context;started=perf_counter();check_deadline(context,'scope indexing')
        self.models.encoder_forward_calls=self.models.nli_forward_calls=self.models.pair_count=self.models.score_calls=0
        self.models.score_seconds=0.
        pages=canonical_pages(pages);ledger=ScopeLedger(case,pages,require_document_anchor=True);self.ledger=ledger
        texts=[s.model_text for p in pages for s in p.spans]
        # Duplicate evidence cannot become independent corroboration.
        unique={}
        for p in pages:
            for s in p.spans:
                if s.model_text not in unique:unique[s.model_text]=s
        spans=[unique[t] for t in sorted(unique)]
        page_map={(p.document_id,p.physical_page):normalized(p.raw_text) for p in pages}
        pre_facts=[self._facts(s,page_map[(s.document_id,s.physical_page)],ledger) for s in spans]
        spans=[s for s,f in zip(spans,pre_facts) if f['eligible']]
        texts=[s.model_text for s in spans]
        c=len(self.criteria);x=torch.zeros(c,4,7);mask=torch.zeros(c,4,dtype=torch.bool)
        selected=[[] for _ in self.criteria];negatives=[[] for _ in self.criteria]
        kinds=[criterion_kind(v['description']) for v in self.criteria]
        codes=torch.tensor([int(k.split('_')[1]) if k.startswith('level_') else {'requirements':10,'environment':11,'target':12}.get(k,0) for k in kinds])
        self.case_pages=pages
        all_text=' '.join(s.model_text for s in spans)
        eligible=[s for s in spans if ledger[s].eligible and s.section_type!='references_or_ack']
        positive_adequacy=any(ledger[s].representative_demonstration for s in eligible)
        self.partial_validation=bool(re.search(r'(?:calibration|validation).{0,35}(?:failed|limited to).{0,45}(?:quarter|percent|stations|sites|coverage)|(?:only|approximately).{0,15}\d+\s*percent.{0,70}(?:model|basin).{0,30}calibrat|overall.{0,45}(?:unsatisfactory|failed)|model performance.{0,30}(?:not satisfactory|unsatisfactory)',all_text)) and not positive_adequacy
        observed=any(re.search(r'calibrat|validat',s.model_text) and (f:=self._facts(s,page_map[(s.document_id,s.physical_page)],ledger))['past'] and not f['future'] and not f['negative'] for s in eligible) and bool(re.search(r'observed|measured|field data|water.level|streamflow',all_text))
        statistical=bool(re.search(r'regression|surrogate|bayesian',ledger.target_text))
        physical=bool(re.search(r'groundwater|hydrologic|hydraulic|salinity|recharge|runoff|watershed|water.budget|storm|coastal|\bmodels?\b',ledger.target_text)) and not statistical
        self.model_demo=physical and observed and not self.partial_validation
        self.field_workflow=bool(re.search(r'survey|monitoring.*system|mapping.*workflow|field structures',ledger.target_text)) and bool(re.search(r'\b(?:19|20)\d{2}\b',all_text))
        self.span_vectors={}
        if not spans:
            stats=dict(spans_embedded=0,encoder_forwards=0,nli_forwards=0,nli_pairs=0,max_length=256,feature_seconds=perf_counter()-started,domain_relevance=0.,domain_top5=0.,target_coverage=0.)
            return dict(features=x,mask=mask,selected=selected,negatives=negatives,codes=codes,stats=stats,qualities=x[...,4])
        query=[criterion_hypothesis(c['description'],ledger.target,case.get('intended_environment','')) for c in self.criteria]
        target_query=compact_scope(ledger.target)+' '+compact_scope(case.get('intended_application',''))
        vectors,nunique=self._embed(texts+query+[target_query]);dense=vectors[len(spans):len(spans)+c]@vectors[:len(spans)].T
        # Shared with the v3 evidence ranker so the same spans are not embedded twice.
        self.span_vectors=dict(zip(texts,vectors[:len(spans)]))
        domain_dense=vectors[-1]@vectors[:len(spans)].T
        target_words=set(tokens(ledger.target));overlap=torch.tensor([len(target_words&set(tokens(t)))/max(1,len(target_words)) for t in texts])
        domain=torch.maximum(domain_dense.clamp(0,1),overlap);r_domain=float(domain.max())
        # Recorded for the phase-20 scope check: the max above lets one generic passage make any target look relevant.
        r_top5=float(domain_dense.topk(min(5,len(texts))).values.mean());doc_words=set().union(*(set(tokens(t)) for t in texts))
        r_cover=len(target_words&doc_words)/max(1,len(target_words))
        bm=BM25(texts);verifier=RetrieverVerifier(self.criteria,self.models);page_map={(p.document_id,p.physical_page):normalized(p.raw_text) for p in pages}
        facts=[self._facts(s,page_map[(s.document_id,s.physical_page)],ledger) for s in spans]
        records=[];premises=[];hypotheses=[];structural=[]
        attr=f'This passage reports completed testing, validation, or operational results achieved by {compact_scope(ledger.target)} itself, not background literature or future plans.'
        refute=f'Testing, validation, qualification, or operation of {compact_scope(ledger.target)} failed, did not meet requirements, or was never performed.'
        for j,(criterion,kind) in enumerate(zip(self.criteria,kinds)):
            lexical=torch.tensor(bm.scores(query[j]),dtype=torch.float32);lexical/=lexical.max().clamp_min(1)
            preliminary=.55*dense[j]+.35*lexical+.1*domain
            preliminary_values=preliminary.tolist();dense_values=dense[j].tolist()
            # Generic verb/type cues retain exact demonstrations even in long reports.
            cue={'level_3':r'analytical|critical function|proof.of.concept','level_4':r'laborator|breadboard|test harness|\bbench\b|unit cases|in vitro|controlled (?:synthetic|trial|input)',
                 'level_5':r'calibrat|validat|regression|r2|r.squared|model.*(?:computed|performance|results)','level_6':r'calibrat|validat|prototype|demonstrat',
                 'level_7':r'prototype|operational|streamstats|web application|survey|deployed',
                 'level_8':r'qualif|compatibility','level_9':r'deployed|deployment|operated|operational|used successfully|mission'}.get(kind,r'principle|concept|criteria|configuration|test')
            cue_indices=[i for i,f in enumerate(facts) if re.search(cue,f['t'])]
            allowed=[i for i,f in enumerate(facts) if kind in ('level_1','level_2') or (f['eligible'] and not f['future'])]
            allowed_set=set(allowed)
            shortlist=set(sorted(allowed,key=lambda i:-preliminary_values[i])[:64])|set(sorted((i for i in cue_indices if i in allowed_set),key=lambda i:-preliminary_values[i])[:64])
            scored=[]
            for i in shortlist:
                s=spans[i];f=facts[i];p=page_map[(s.document_id,s.physical_page)]
                old=verifier._entails(kind,s,p,ledger)
                strength=self._structural(kind,s,p,ledger,f,old)
                if kind not in ('level_1','level_2') and (not f['eligible'] or f['future']):continue
                score=preliminary_values[i]+5*strength
                if strength or f['failure'] or dense_values[i]>.15:scored.append((score,i,strength))
            scored.sort(key=lambda v:(-v[0],texts[v[1]]))
            # Reserve a counterevidence slot; four positive pages must not crowd out
            # a later explicit same-target failure. Component losses remain excluded.
            counter=[v for v in scored if facts[v[1]]['failure'] and not ledger[spans[v[1]]].component_loss and re.search(cue,facts[v[1]]['t'])]
            if counter and kind.startswith('level_') and kind not in ('level_1','level_2'):
                best=counter[0];scored=[best]+[v for v in scored if v[1]!=best[1]]
            seen=set()
            for _,i,strength in scored:
                s=spans[i];loc=(s.document_id,s.physical_page)
                if loc in seen:continue
                seen.add(loc);k=len(selected[j]);selected[j].append(s);structural.append(strength)
                records.append((j,k,i,strength))
                premises.extend([s.model_text]*3);hypotheses.extend([query[j],attr,refute])
                if len(selected[j])==4:break
        if premises:
            probs,npairs=self._nli(premises,hypotheses)
        else:probs=torch.empty(0);npairs=0
        for r,(j,k,i,struct) in enumerate(records):
            pc,pa,pr=map(float,probs[3*r:3*r+3]);f=facts[i];kind=kinds[j];s=spans[i];scope=ledger[s]
            structured = struct*(.85+.15*pc) if kind in ('level_1','level_2') else struct*(.70+.30*pa) if struct>=.95 else struct*(.20+.80*max(pc,pa))
            quality=max(structured,pc*math.sqrt(pa*float(domain[i])))
            if kind not in ('level_1','level_2') and struct<.95 and pa<.15 and pc<.70:quality=min(.30,quality)
            if not struct and kind in ('level_4','level_6','level_7','level_8','level_9','requirements'):quality=0.
            # Level 5 has no structural cue only when nothing representative was validated; NLI alone must not carry it (it is capped, not zeroed).
            if not struct and kind=='level_5':quality=min(.30,quality)
            if kind not in ('level_1','level_2') and (not f['eligible'] or f['future'] or (f['negative'] and kind.startswith('level_'))):quality=0.
            if kind=='target' and (not f['past'] or not scope.empirical):quality=0.
            # A failed metric or lost sensor is not a full-system readiness refutation.
            explicit_failure=f['failure'] and not scope.component_loss and kind not in ('requirements','environment','target','level_1','level_2')
            global_failure=bool(re.search(r'failed all|none .*criteria.*met|not qualified|never',f['t']))
            # An explicit lexical global failure needs only moderate NLI agreement; anything else keeps the 0.70 bar.
            if explicit_failure and pr>=(.5 if global_failure else .7):
                negatives[j].append(dict(span=s,refutation=pr,criterion=pc,global_failure=global_failure))
            n=len(re.findall(r'\w+',s.model_text));metric=sum(ch.isdigit() for ch in s.model_text)/max(1,len(s.model_text))
            x[j,k]=torch.tensor([pc,pa,pr,struct,min(1.,quality),float(domain[i]),metric])
            mask[j,k]=quality>.30
        self.models.score_calls=int(bool(premises));self.models.pair_count=len(premises);self.models.score_seconds=perf_counter()-started
        stats=dict(spans_embedded=len(spans),unique_encoder_inputs=nunique,encoder_forwards=self.models.encoder_forward_calls,nli_forwards=self.models.nli_forward_calls,
                   nli_pairs=len(premises),unique_nli_pairs=npairs,max_length=256,feature_seconds=self.models.score_seconds,domain_relevance=r_domain,domain_top5=r_top5,target_coverage=r_cover,
                   partial_validation=self.partial_validation,physical_model_demonstration=self.model_demo)
        return dict(features=x,mask=mask,selected=selected,negatives=negatives,codes=codes,stats=stats,qualities=x[...,4])

    @torch.inference_mode()
    def evaluate(self,pages,case,context=None):
        packet=self.features(pages,case,context);check_deadline(context,'coupled head')
        if self.head is None:raise RuntimeError('Trained v2 head is required')
        x,mask=packet['features'],packet['mask'];out=self.head(x.unsqueeze(0),mask.unsqueeze(0),packet['codes'])
        statuses={};evidence={};missing={};rationales={};details={};supported=[];conflicts=[]
        page_map={(p.document_id,p.physical_page):p.raw_text for p in self.case_pages}
        conflict_context=bool(re.search(r'same configuration|same .*test date|records.*disagree|no adjudication', ' '.join(normalized(p.raw_text) for p in pages)))
        for j,c in enumerate(self.criteria):
            cid=c['criterion_id'];kind=criterion_kind(c['description']);direct=float(out['direct'][0,j]);p=float(out['criterion_probabilities'][0,j])
            neg=packet['negatives'][j];positive=direct>=.70
            conflict=positive and any(n['refutation']>=.50 and n['global_failure'] for n in neg) and conflict_context
            if conflict:conflicts.append(cid)
            met=p>=.5 and direct>.30 and bool(packet['selected'][j])
            refuted=not met and any(n['refutation']>=.75 and n['criterion']<.35 for n in neg)
            statuses[cid]='met' if met else 'not met' if refuted else 'insufficient evidence'
            order=sorted(range(len(packet['selected'][j])),key=lambda k:(-float(x[j,k,4]),packet['selected'][j][k].model_text))
            chosen=[packet['selected'][j][k] for k in order if float(x[j,k,4])>.30][:3] if met else []
            evidence[cid]=[dict(document_id=s.document_id,page=s.physical_page,supporting_span=s.raw_slice) for s in chosen]
            if met:
                rationales[cid]='Evidence passes the model scope, structural/domain quality and bounded-calibration rules. Contrastive NLI scores are reported separately; structural analogies may dominate.'
                if kind.startswith('level_'):supported.append(int(kind.split('_')[1]))
            elif not refuted:missing[cid]=f'For {case["assessment_target"]["description"]}, the assessment did not find sufficient in-scope completed evidence establishing: {c["description"]}'
            else:rationales[cid]='Explicit in-scope failure/negation is supported by contrastive refutation NLI.'
            details[cid]=dict(kind=kind,strength=p,direct_quality=direct,conflict=conflict,
                             selected=[s.serialize(page_map[(s.document_id,s.physical_page)]) for s in chosen],
                             candidate_scores=[dict(document_id=s.document_id,page=s.physical_page,criterion_nli=float(x[j,k,0]),attribution_nli=float(x[j,k,1]),
                                                    refutation_nli=float(x[j,k,2]),structural=float(x[j,k,3]),quality=float(x[j,k,4]),learned_weight=float(out['span_weights'][0,j,k])) for k,s in enumerate(packet['selected'][j])])
        check_deadline(context,'readiness decoding')
        peak=max(supported,default=None);raw=ordinal_probabilities(out['ordinal_logits'],self.calibration['ordinal_temperature'])[0]
        probability=coupled_distribution(raw,supported,peak)
        learned_q=float(out['abstention_logit'].sigmoid()[0]);reason=None
        if conflicts:q=max(.8,learned_q);reason='conflicting evidence'
        elif not supported:
            q=1.;reason='out of scope' if packet['stats']['domain_relevance']<.18 else 'insufficient evidence'
        else:q=min(.12,learned_q)
        return dict(criterion_status=statuses,evidence_reference=evidence,missing_evidence=missing,criterion_rationale=rationales,details=details,
                    neural_belief=dict(probabilities=probability.tolist(),abstention=q,reason=reason,peak=peak,supported=supported,
                                       calibration=self.calibration,provenance=self.checkpoint_metadata),retrieval_stats=packet['stats'])

    def close(self):
        self.head=None;self.models.close()
