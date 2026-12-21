# Research data handling

This is an observation tool, not a student assessment system. Before processing school footage, ensure appropriate permission and consent/assent as applicable and approval under institutional research and data handling processes. Cloud processing must be authorized separately where relevant.

- Use local authorized files and a restricted Pod.
- The public GitHub repository contains source and documentation only; it is not authorized storage for research data.
- ONNX Runtime platform-specific telemetry is disabled before model sessions; this is not a network isolation guarantee for all third-party libraries or the Pod provider. Test the runtime and network controls using synthetic data before processing actual classroom footage.
- Do not upload classroom footage or annotated outputs to GitHub. Private GitHub does not make raw subject data appropriate to commit.
- Person-first uses detector-box geometry and short motion association only, with no appearance descriptors or face matching; it cannot reliably recover identity after long occlusion. Pose/face crops are transient in-memory model inputs.
- IDs are temporary across each video run, non-identifying within the system, and cannot establish who a student is. Video may still make people identifiable.
- No names, face recognition, face embeddings, class ranking, emotional profiling, attention scoring, or automated decisions about individuals.
- The person-first diagnostic persons.csv contains anonymous per-frame detector boxes, confidence and short-lived track IDs, including unselected candidates; treat it as restricted research data.
- Track/subject/slot CSV exports contain timing and pose-motion indicators and therefore remain restricted research data. No raw facial landmarks exported in this version.
- Resource telemetry (telemetry.csv) is sampled locally and not sent to an external analytics service by the sampler; it records device and process metrics only.
- Optional face mode composites enlarged face crops and landmark dots into the annotated video, not separate crop files. Outputs can make subjects easier to identify and require restricted handling. Numeric face counts and approximate angles are exported, but not raw facial landmark arrays or face embeddings. Use appropriate permission covering processing of face geometry, cloud transfer, and client demonstrations.
- Stable mode keeps at most a short in-memory annotated face tile for labeled visual HOLD, cleared on expiry/slot change; no separate face images or face embeddings are exported. Retention in the annotated video follows the research output rules.
- Optional facial geometry records only visible lip/brow geometric quantities and descriptive measurement flags in restricted facial_geometry.csv. A temporary in-memory numeric brow reference is reset on invalid observations or slot changes. No emotional classification, face embeddings, raw landmark export or automated assessment.
- Optional facial activity records only short-window visible landmark geometry changes and missing-data reasons, not emotions or student profiles, in restricted per-frame CSVs. Do not use this descriptive signal for student ranking, evaluation, discipline, or psychological interpretation. No raw face landmark arrays are exported.
- No original audio in output.
- Only share client examples if rights and permissions cover that sharing. Prefer authorized staged/de-identified demo footage.
- Apply access control and retention/deletion policies approved by the researcher and institution.
