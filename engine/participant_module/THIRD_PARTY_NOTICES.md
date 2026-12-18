# Third-party notices

Original assessment-engine code (participant_module/) and the team-trained assets in assets/
(athena_profile_v3.json, athena_readiness_head.pt) are provided under the MIT licence in LICENSE.
No third-party source code, public model weights, PDFs, page text or figures are vendored.

Runtime dependencies are supplied by the APCTT common base environment
(base_id apctt-base-9e7fe1324bb6; exact versions in the kit's requirements-base.lock).
Tested with that base: CPython 3.12, torch 2.11.0+cu128, transformers 5.19.0, tokenizers 0.23.3,
safetensors 0.8.0, numpy 2.5.3, pypdfium2 5.14.0, pypdf 6.19.0.

Dependencies used at inference and their licences:
- pypdfium2 (Apache-2.0 or BSD-3-Clause; PDFium's bundled notices apply): preferred PDF text extraction.
- pypdf (BSD-3-Clause): PDF text fallback.
- numpy (BSD-3-Clause): readiness-profile classifier arithmetic.
- torch (BSD-3-Clause), transformers (Apache-2.0), tokenizers (Apache-2.0), safetensors (Apache-2.0): neural runtime.
- apctt_contracts (MIT, part of the kit): optional extra result validation in development only;
  not required inside the organizer's worker.

Catalogue models loaded from the organizer's read-only model store (never shipped or downloaded):
- sentence-transformers/all-MiniLM-L6-v2, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, Apache-2.0.
- MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c, revision bddf8c5411c34ac3565e16e04384fd68b2618dda, MIT.
- Qwen/Qwen3-1.7B, revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, Apache-2.0 (frozen; only yes/no
  next-token log-odds are read).
The model store retains the models' licence files. Catalogue weights are frozen and not fine-tuned.

Development reports: Credit: U.S. Geological Survey. See declaration.json and the public manifest
for source URLs, hash provenance and third-party figure caveats.
