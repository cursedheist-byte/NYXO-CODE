# NYXO-CODE Dataset Policy

**Document status:** Mandatory policy before data acquisition  
**Dataset status:** No dataset has been downloaded or approved  
**Owner approval:** Required for every source and every training manifest

## 1. Purpose

Dataset engineering is a core research discipline in NYXO-CODE. Publicly
reachable code, documentation, images, or conversations are not automatically
permitted for every training, commercial, or redistribution purpose. The
project must know where data came from, what rights apply, how it was changed,
and whether it can be used for the intended experiment.

## 2. Target data categories

Potential sources may include:

- High-quality source code in the priority languages.
- Programming documentation and standards.
- Code explanations and educational material.
- Software engineering examples and bug-fix histories.
- Repository-level files with dependency and build context.
- Instruction-following and requirement-analysis examples.
- Reasoning and debugging examples where their rights and quality are clear.
- UI and visual programming examples.
- English, Hindi, Hinglish, and multilingual programming instructions.

Each category requires its own quality, licensing, privacy, and contamination
review. A single broad “web data” label is not sufficient provenance.

## 3. Source approval requirements

Before a source enters an approved manifest, record:

- Source name and stable locator.
- Provider or author where known.
- Access date and acquisition method.
- License name, version, URL, and applicable restrictions.
- Whether commercial training, modification, redistribution, and derived model
  use are permitted or uncertain.
- Terms of service and robots/access constraints where relevant.
- Copyright, attribution, notice, share-alike, patent, or other obligations.
- Personal-data and sensitive-content risk.
- Planned transformations and retention period.
- Owner approval and reviewer identity.

If rights are ambiguous, the source is excluded until resolved. Legal review
may be required for high-risk sources; technical documentation must not pretend
to provide legal approval.

## 4. Provenance and manifests

Every acquired object or immutable source snapshot must be traceable through a
manifest containing:

```text
source_id
source_locator
snapshot_or_version
acquisition_timestamp
license_record_id
content_hash
file_or_sample_count
language_or_modality
preprocessing_version
privacy_review_status
inclusion_or_exclusion_reason
owner_approval_reference
```

Processed shards must retain a link to their source manifest and transformation
configuration. A generated training example must identify the source records
used to produce it.

## 5. Quality control

Approved preprocessing should address:

- Corrupt, truncated, binary, or undecodable files.
- Generated, duplicated, or near-duplicated content.
- Empty, trivial, or non-instructional samples.
- Broken code and mismatched language labels.
- Malformed markup and unsafe parser inputs.
- Secrets, credentials, API keys, and private keys.
- Personal data and unnecessary identifying information.
- Malware or exploit payloads requiring special handling.
- Low-quality machine translations or misleading explanations.
- Toxic or abusive content where it is not required for the task.

Filters must be measured for false positives and false negatives. Removing a
sample without recording why makes later auditing impossible.

## 6. Deduplication and leakage control

Deduplication must operate at exact and near-duplicate levels where practical,
including normalized code, documentation, prompts, images, and generated
variants. The policy must define which copy is retained and how provenance is
preserved.

Benchmark and validation contamination controls must include:

- Known benchmark content fingerprints or exclusion lists where permitted.
- Temporal and source-based checks where useful.
- Similarity checks against evaluation fixtures.
- Separation of training, validation, development, and final test data.
- A record of unresolved contamination risk.

No benchmark score is considered trustworthy if the corresponding test data
may have entered training or prompt-tuning data without disclosure.

## 7. Privacy and personal data

The project should minimize collection of personal data and exclude secrets,
credentials, private repositories, and unrelated personal files. Any data that
could identify a person must have a documented legal and privacy basis, a
retention rule, access control, and deletion process. Do not use the owner's
personal workspace as a casual training corpus.

## 8. Visual data requirements

Visual sources must additionally record:

- Image rights and permitted derivatives.
- Source URL or capture context.
- Resolution, format, and transformation history.
- OCR and embedded text handling.
- Faces, names, email addresses, credentials, and other sensitive content.
- UI/product trademark and trade-dress considerations.
- Image-text alignment quality.
- Whether screenshots contain third-party code or proprietary interfaces.

Screenshots supplied for a specific evaluation or development task must not be
silently added to general training data.

## 9. Multilingual data

The data plan should intentionally represent English, Hindi, Hinglish, and
code-switched programming instructions. Record language labels as uncertain
when needed; do not infer quality from language alone. Evaluate translation,
transliteration, spelling variation, and technical vocabulary separately.

## 10. Dataset splits and versioning

- Split before transformations that could leak information across partitions.
- Keep a stable, immutable validation/test identity for comparable experiments.
- Version manifests, preprocessing code, filter thresholds, and random seeds.
- Do not silently replace a dataset version under the same identifier.
- Keep a changelog for additions, removals, and license-status changes.

## 11. Storage and access

Raw and processed data should remain outside normal source control and are
ignored by the repository rules. Access must be limited to approved project
resources. Checkpoints and generated outputs must not contain unreviewed raw
source or secrets.

## 12. Dataset review gates

Owner approval is required before:

1. Downloading a nontrivial dataset.
2. Accepting a license with attribution, share-alike, or commercial limits.
3. Using private, user-supplied, or sensitive data.
4. Creating synthetic data from external models or services.
5. Adding a dataset to a training manifest.
6. Publishing a dataset, sample, or derived artifact.

## 13. Required dataset artifacts

An approved dataset release must include a data card, source/license register,
manifest, preprocessing configuration, quality report, deduplication report,
privacy review, split definition, known-risk register, and reproducible build
instructions. Until those artifacts exist, the data is not approved for model
training.
