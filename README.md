# substrate-interp

Multi-sensory rendering of language-model internals. A single activation tensor is projected into coupled audio and visual streams, with neither modality derived from the other, in order to surface substrate-level structure that single-modality interpretability tools collapse.

Methodological lineage: Organised Sound 2026 (state-space projection in generative audiovisual composition) and EMERGE-funded nOdes (multi-sensory rendering of research outcomes at community scale). The interpretive move is the same; the substrate has changed from a cellular-automaton state to a transformer activation tensor.

**Sequence.** A public artefact ships first in 2-3 weeks: coupled audiovisual rendering of the refusal direction (Arditi et al, 2024) on Llama-3.1-8B-Instruct, packaged as a web demo, a 60-90 second video, an open-source repo, and a 500-word write-up. The user study and workshop paper run on top of the artefact, not before it.

Hardware target: 36GB M4 Max. Default model: Llama-3.1-8B-Instruct via TransformerLens (Llama-3.2-3B-Instruct as fallback if memory pressure). Default rendering target: browser (three.js + Web Audio).

See `PLAN.md` for the week-by-week artefact plan and the v2 paper arc.

Concept paper: `~/projects/life/research/papers/0. concepts/Multimodal_interpretability_state_projection.md`.
