# Research data handling

This is an observation tool, not a student assessment system. Before processing school footage, ensure appropriate permission and consent/assent as applicable and approval under institutional research and data handling processes. Cloud processing must be authorized separately where relevant.

- Use local authorized files and a restricted Pod.
- The public GitHub repository contains source and documentation only; it is not authorized storage for research data.
- ONNX Runtime platform-specific telemetry is disabled before model sessions; this is not a network isolation guarantee for all third-party libraries or the Pod provider. Test the runtime and network controls using synthetic data before processing actual classroom footage.
- Do not upload classroom footage or annotated outputs to GitHub. Private GitHub does not make raw subject data appropriate to commit.
- IDs are temporary across each video run, non-identifying within the system, and cannot establish who a student is. Video may still make people identifiable.
- No names, face recognition, face embeddings, class ranking, emotional profiling, attention scoring, or automated decisions about individuals.
- Track/subject/slot CSV exports contain timing and pose-motion indicators and therefore remain restricted research data. No raw facial landmarks exported in this version.
- Resource telemetry (telemetry.csv) is sampled locally and not sent to an external analytics service by the sampler; it records device and process metrics only.
- No original audio in output.
- Only share client examples if rights and permissions cover that sharing. Prefer authorized staged/de-identified demo footage.
- Apply access control and retention/deletion policies approved by the researcher and institution.
