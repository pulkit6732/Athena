"""Freeze batch D (phase 20): unseen USGS reports labelled from their abstracts BEFORE any model run, aimed at the levels the
labelled pool lacks (TRL 1-3 had 37 reports and no TRL 1; TRL 8-9 had 9). Fresh confirmation set for every phase-20 change.

Labels are team (assistant) labels from the abstract against the NASA TRL definitions and docs/TRL_LABELLING_RUBRIC.md; NOT expert labels.
Candidates: receipts/phase20/batch_d_candidates.json (scripts/phase20/find_batch_d.py, already excludes every report used anywhere).
Writes ../phase17_pdfs/<id>.pdf, build/phase20/requests_d/<id>.json, receipts/phase20/batch_d_protocol.json (+ .sha256).
Run (pinned base, network for the downloads, e.g. a gnodes job): python freeze_batch_d.py [d|e]   (batch E: same rules, requests_e, batch_e_protocol)
"""
import base64, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KIT / 'scripts/phase17'))
import freeze_lowtrl_set as F  # noqa: E402  (same download, size and page checks as the earlier sets)

REQ, OUT = KIT / 'build/phase20/requests_d', KIT / 'receipts/phase20'
# id: (target description, intended environment, reference TRL or None = not determinable, acceptable band, label confidence)
L_D = {
    # ---- TRL 1-3: principles, concept, proof of concept
    'sir20235042': ('Selenium-hazard knowledge base for designing future Salton Sea wetland projects', 'Salton Sea, California', 1, [1, 2], 'low'),
    'sir20255064': ('Grammar-to-graph method that transforms data annotations into semantic RDF triples', 'scientific data annotation and knowledge graphs', 3, [2, 3, 4], 'medium'),
    'ofr98362': ('Sand fill as an inhibitor of air convection in deep seismometer vaults', 'long-period seismometer vaults', 4, [3, 4, 5], 'low'),
    # ---- TRL 5-6: methods applied to real data in a study area
    '70267362': ('Near-real-time scheme for mapping changes in induced-earthquake rates', 'central and eastern United States', 5, [4, 5, 6], 'low'),
    'sir20245059': ('Groundwater flow model of the Des Moines River alluvial aquifer', 'Des Moines, Iowa', 6, [5, 6, 7], 'medium'),
    'sir20235094': ('Hydrogeologic conceptual model of groundwater occurrence and brine discharge to the Dolores River', 'Paradox Valley, Colorado', 6, [5, 6, 7], 'low'),
    # ---- TRL 8: final system qualified against requirements
    'ofr20261022': ('US XPD-24-200 isokinetic collapsible-bag suspended-sediment and water-quality sampler', 'rivers and streams sampled by federal agencies', 8, [7, 8, 9], 'medium'),
    'ofr20221036': ('Federal Interagency Sedimentation Project (FISP) bag samplers (intake-efficiency qualification)', 'rivers and streams sampled by federal agencies', 8, [7, 8, 9], 'medium'),
    'tm14A1': ('Scoops3D software for three-dimensional slope-stability analysis of digital landscapes', 'landslide hazard assessment', 8, [7, 8, 9], 'medium'),
    'ofr20231033': ('Radiometric and geometric calibration procedure for uncrewed aircraft systems (UAS) imagery', 'USGS UAS data acquisition', 8, [7, 8, 9], 'low'),
    'tm1D8': ('Passive (no-purge) sampling of groundwater wells for water chemistry', 'groundwater-quality monitoring wells', 8, [7, 8, 9], 'low'),
    # ---- TRL 9: in routine operational use over a stated period
    'tm11D3': ('Trigonometric leveling with total stations for USGS vertical-control networks', 'USGS streamgage and field-site surveying', 9, [8, 9], 'medium'),
    'tm5A11': ('USGS Noble Gas Laboratory procedures for measuring dissolved gases and noble-gas isotopes', 'USGS Noble Gas Laboratory, Denver', 9, [8, 9], 'medium'),
    'tm1D7': ('High-frequency groundwater-quality monitoring stations (design, operation and data processing)', 'USGS groundwater-quality monitoring network', 9, [8, 9], 'medium'),
    'tm2A22': ('Long Term Resource Monitoring aquatic vegetation sampling procedure', 'Upper Mississippi River System study pools', 9, [8, 9], 'medium'),
    'sir20255102': ('Cook County Precipitation Network of 25 gages', 'Cook County, Illinois', 9, [8, 9], 'medium'),
    'tm1D12': ('Automatic samplers for surface-water quality and sediment data collection', 'USGS surface-water and sediment monitoring', 9, [8, 9], 'medium'),
    'tm1D11': ('Field-deployable fluorometers for dissolved organic matter, hydrocarbons and other substances in water', 'USGS surface-water and groundwater investigations', 9, [8, 9], 'low'),
    'tm9A6.2': ('National Field Manual procedure for measuring dissolved oxygen in water', 'USGS water-quality field data collection', 9, [8, 9], 'medium'),
}
L_E = {  # batch E: confirmation set for changes trained WITH batch D (e.g. the TRL 8-9 head); includes typical TRL 5-7 reports
    'ofr811046': ('National Digital Seismograph Network (preliminary design)', 'United States national seismic monitoring', 2, [1, 2, 3], 'medium'),
    'ofr82703': ('Global Telemetered Seismograph Network (design concepts)', 'global real-time seismic data acquisition', 2, [1, 2, 3], 'medium'),
    'wri844128': ('Conceptual groundwater-quality monitoring network for San Fernando Valley', 'San Fernando Valley, California', 2, [1, 2, 3], 'medium'),
    'sir20085175': ('Seismic-based gas-hydrate prospect assessment procedure (theoretical considerations)', 'Alaska North Slope', 2, [1, 2, 3], 'low'),
    'itr030006': ('Long-term ecological monitoring framework (prototype for the national park network)', 'Olympic National Park', 3, [2, 3, 4], 'low'),
    'wri034057': ('Methodology for estimating remediation times under monitored natural attenuation', 'contaminated groundwater sites', 5, [4, 5, 6], 'low'),
    'sir20145111': ('Integrated hydrologic model of Pajaro Valley (MODFLOW-OWHM)', 'Pajaro Valley, California', 6, [5, 6, 7], 'medium'),
    'sir20135049': ('Groundwater-flow simulation of shallow groundwater in the Matanuska-Susitna Valley', 'Matanuska-Susitna Valley, Alaska', 6, [5, 6, 7], 'medium'),
    'sir20135052': ('Surrogate technologies (acoustic and turbidity) to estimate suspended sediment', 'Clearwater River, Idaho', 6, [5, 6, 7], 'medium'),
    'ofr20241063': ('Decompartmentalization Physical Model high-flow release experiment', 'central Everglades, Florida', 6, [5, 6, 7], 'medium'),
    'sir20145193': ('Initial abstraction and constant loss model with unit-hydrograph methods for urban basins', 'urban areas in and near Missouri', 6, [5, 6, 7], 'low'),
    'ofr20181155': ('ShakeAlert earthquake early warning system (revised technical implementation plan)', 'West Coast of the United States', 7, [6, 7, 8], 'low'),
    'wri964240': ('Full Equations (FEQ) model for unsteady open-channel flow (computer program)', 'one-dimensional unsteady flow in open channels', 8, [7, 8, 9], 'medium'),
    'tm6B3': ('SPARROW surface water-quality model (theory, application and user documentation)', 'watershed water-quality assessment', 8, [7, 8, 9], 'medium'),
    'sir20245054': ('USGS Precipitation Chemistry Quality Assurance programs for the National Atmospheric Deposition Program', 'NADP monitoring networks', 9, [8, 9], 'medium'),
    'ofr20241077': ('Landsat calibration and validation operations of the ECCOE', 'Landsat satellite missions in operation', 9, [8, 9], 'medium'),
    'ds260': ('Beach Morphology Monitoring Program methods (1997-2005)', 'Columbia River Littoral Cell', 9, [8, 9], 'low'),
    'sir20215063': ('Crest-stage gage network for peak-flow data', 'Montana', 9, [8, 9], 'medium'),
}
L_F = {  # batch F (phase 21): the organizer's TRL 6-9 patterns (public-case rationales), labels from abstracts before any run
    'sir20235068': ('Flood-inundation map library for Fourmile Creek', 'Silver Grove, Kentucky', 7, [6, 7, 8], 'medium'),
    'sir20205057': ('Flood-inundation map library for the Blue River near Red Bridge Road', 'Kansas City, Missouri', 7, [6, 7, 8], 'medium'),
    'sir20195017': ('Flood-inundation map library and precipitation-runoff model', 'Muskingum Watershed Conservancy District, Ohio', 7, [6, 7, 8], 'low'),
    'sir20185114': ('Flood-inundation map library for the South Platte River', 'Fort Morgan, Colorado', 7, [6, 7, 8], 'medium'),
    'sir20175116': ('Flood-inundation map libraries for the Meramec River', 'Valley Park and Fenton, Missouri', 7, [6, 7, 8], 'medium'),
    'sir20175024': ('Flood-inundation map library for Johnson Creek', 'Portland, Oregon', 7, [6, 7, 8], 'medium'),
    'sir20165108': ('Flood-inundation map library for the Licking River and South Fork Licking River', 'Falmouth, Kentucky', 7, [6, 7, 8], 'medium'),
    'sir20245115': ('Flood-inundation map library for the Cuyahoga River', 'Jaite, Ohio', 7, [6, 7, 8], 'medium'),
    'sir20185146': ('Massachusetts Sustainable-Yield Estimator decision-support tool (daily streamflow and water availability)', 'Massachusetts rivers', 7, [6, 7, 8], 'low'),
    'tm6H1': ('Basin Characterization Model version 8 (BCMv8) regional water-balance software package', 'regional water-balance modelling', 8, [7, 8, 9], 'medium'),
    'ofr20161086': ('MODPATH version 7 particle-tracking program for MODFLOW', 'groundwater flow-path analysis', 8, [7, 8, 9], 'medium'),
    'ofr200092': ('MODFLOW-2000 modular groundwater-flow model', 'groundwater flow simulation', 8, [7, 8, 9], 'low'),
    'ofr0182': ('MODFLOW-2000 Link-AMG (LMT) package', 'groundwater flow simulation with MODFLOW-2000', 8, [7, 8, 9], 'low'),
    'ofr20051087': ('Federally approved (FISP) sediment and water-quality samplers', 'federal stream sampling', 8, [7, 8, 9], 'low'),
    'ofr20121263': ('Storm-tide and flood monitoring network of water-level and barometric sensors', 'Gulf Coast during Hurricane Isaac (2012)', 9, [8, 9], 'medium'),
    'ofr20151081': ('Temporary storm-surge and barometric-pressure sensor network', 'eastern Massachusetts coast during the January 2015 blizzard', 9, [8, 9], 'medium'),
    'sir20225040': ('USGS flood-response and peak-streamflow measurement operations', 'Puerto Rico during Hurricane Maria (2017)', 9, [8, 9], 'low'),
    'ds1094': ('Hurricane high-water-mark survey operations', 'coastal Connecticut, Rhode Island and Massachusetts after Hurricane Sandy', 9, [8, 9], 'low'),
    'sir20155036': ('Storm-tide sensor network and analysis', 'New York during Hurricane Sandy', 9, [8, 9], 'low'),
    'sir20265034': ('Hydrologic flow model of Zuni Salt Lake and surrounding areas', 'west-central New Mexico', 6, [5, 6, 7], 'medium'),
    'pp1906': ('Calibrated groundwater model for stream capture from pumping', 'middle Humboldt River Basin, Nevada', 6, [5, 6, 7], 'medium'),
    'sir20245121': ('Updated and recalibrated Santa Rosa Plain Hydrologic Model', 'Santa Rosa Plain, California', 6, [5, 6, 7], 'medium'),
    'sir20245082': ('Numerical groundwater-flow model with projected climate scenarios', 'Washita River alluvial aquifer, Oklahoma', 6, [5, 6, 7], 'medium'),
    'sir20245044': ('Transient groundwater-flow model of the Long Island aquifer system', 'Long Island, New York', 6, [5, 6, 7], 'medium'),
    'sir20235096': ('Groundwater-flow model of the Treasure Valley, 1986-2015', 'Treasure Valley, Idaho and Oregon', 6, [5, 6, 7], 'medium'),
    'sir20235072': ('Groundwater-flow model for simulated groundwater availability', 'Washita River reaches 3 and 4, Oklahoma', 6, [5, 6, 7], 'medium'),
}
L_N = {  # batch N (phase 21): non-technical documents (strategies, visions, workshop proceedings, summaries) -> expected abstention
    'sir20265029': ('Postfire cascading-hazard interventions identified at a workshop', 'northern California', None, [], 'medium'),
    'cir1568': ('USGS strategy for a hazard-ready Nation', 'United States natural-hazard science', None, [], 'medium'),
    'cir1563': ('Albuquerque Seismological Laboratory strategic vision', 'global seismographic networks', None, [], 'medium'),
    'fs20253003': ('Abandoned mine inventory of the United States', 'abandoned hard-rock mine lands', None, [], 'low'),
    'sir20255053': ('Evaluation of wildland fire models with remotely sensed data (workshop)', 'wildland fire modelling', None, [], 'medium'),
    'ofr20241081': ('Asia-Pacific wildlife health collaboration (workshop proceedings)', 'Asia-Pacific region', None, [], 'medium'),
    'cir1561': ('ShakeAlert communication, education and outreach strategy', 'West Coast earthquake early warning users', None, [], 'medium'),
    'cir1560': ('Science strategy for white-nose syndrome and bat health', 'North American bat populations', None, [], 'medium'),
    'ofr20251044': ('USGS PFAS science insights and strategic opportunities', 'PFAS research in the United States', None, [], 'medium'),
    'cir1556': ('USGS pollinator science strategy 2025-35', 'pollinator research', None, [], 'medium'),
    'cir1558': ('Science strategy for highly pathogenic avian influenza', 'wildlife disease surveillance', None, [], 'medium'),
}
SETS = {'d': L_D, 'e': L_E, 'f': L_F, 'n': L_N}


def main():
    import pypdfium2 as pdfium
    which = sys.argv[1] if len(sys.argv) > 1 else 'd'
    if which not in SETS:
        raise SystemExit('usage: freeze_batch_d.py [d|e|f|n]')
    global REQ
    labels, REQ = SETS[which], KIT / f'build/phase20/requests_{which}'
    other = set().union(*(set(v) for k, v in SETS.items() if k != which))
    if set(labels) & other:
        raise SystemExit(f'reports labelled in two batches: {sorted(set(labels) & other)}')
    try:
        pool = json.loads((OUT / ('batch_f_candidates.json' if which in ('f', 'n') else 'batch_d_candidates.json')).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise SystemExit(f'cannot read the batch-D candidates: {e}')
    if (OUT / f'batch_{which}_protocol.json').exists():
        raise SystemExit(f'batch {which.upper()} is frozen already')
    missing = sorted(set(labels) - set(pool))
    if missing:
        raise SystemExit(f'labelled reports that are not unseen candidates: {missing}')
    try:
        F.PDFS.mkdir(exist_ok=True); REQ.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(f'cannot create output folders: {e}')
    cases, skipped = [], []
    for iid, (target, env, ref, acc, conf) in labels.items():
        p = pool[iid]; dest = F.PDFS / f'{iid}.pdf'
        try:
            if not dest.exists():
                body = F.fetch(p['pdf_url'])
                if body is None:
                    skipped.append((iid, 'download failed or over 50 MiB')); continue
                tmp = dest.with_suffix('.tmp'); tmp.write_bytes(body); tmp.replace(dest)
            data = dest.read_bytes()
        except OSError as e:
            skipped.append((iid, f'cannot store or read the PDF: {e}')); continue
        try:
            doc = pdfium.PdfDocument(str(dest)); n = len(doc); chars = sum(len(doc[i].get_textpage().get_text_range()) for i in range(min(n, 5)))
        except Exception as e:  # pdfium raises its own error type
            skipped.append((iid, f'unreadable: {e}')); continue
        if n > F.MAX_PAGES or chars < 500:
            skipped.append((iid, f'pages {n}, text chars in first 5 pages {chars}')); continue
        sha = hashlib.sha256(data).hexdigest()
        case = dict(case_id=f'CASE-{iid}', schema_version='apctt-pdf-example-v1', checklist_version='APCTT-2026-CHECKLIST-v1', input_profile='pdf_report',
                    assessment_as_of=None, title=p['title'][:200], intended_application='Assess evidence for the named technology', intended_environment=env,
                    assessment_target=dict(target_id=f'T-{iid}'.upper(), type='technology', description=target),
                    documents=[dict(document_id='D1', title=p['title'][:200], document_date=str(p['year']), language='en', format='pdf', sha256=sha,
                                    content_base64=base64.b64encode(data).decode())])
        try:
            (REQ / f'{iid}.json').write_text(json.dumps(dict(case=case, request_id=f'req-{iid}')), encoding='utf-8')
        except OSError as e:
            skipped.append((iid, f'cannot write the request file: {e}')); continue
        cases.append(dict(name=iid, indexId=iid, year=p['year'], title=p['title'], pdf_url=p['pdf_url'], pdf_sha256=sha, page_count=n,
                          assessment_target=dict(type='technology', description=target), intended_environment=env, reference_trl=ref,
                          acceptable=acc, label_confidence=conf, abstract=p['abstract'][:700]))
        print(iid, n, 'pages', round(len(data) / 1e6, 1), 'MB', flush=True)
    proto = dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
                 label_origin='Team (assistant) labels from abstracts vs NASA TRL definitions; NOT expert labels; written before any model run on these reports',
                 n=len(cases), skipped=skipped, cases=cases)
    try:
        text = json.dumps(proto, indent=1)
        (OUT / f'batch_{which}_protocol.json').write_text(text, encoding='utf-8')
        (OUT / f'batch_{which}_protocol.sha256').write_text(hashlib.sha256(text.encode()).hexdigest(), encoding='utf-8')
    except OSError as e:
        raise SystemExit(f'cannot write protocol: {e}')
    print('frozen', len(cases), 'cases; skipped', skipped)


if __name__ == '__main__':
    main()
