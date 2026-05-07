# substrate-interp — plan

## Goal

A public interpretability artefact in 2-3 weeks: coupled audiovisual rendering of the **refusal direction** (Arditi et al, 2024) in an instruction-tuned language model, shipped as a web demo, a 60-90 second video, an open-source repo, and a 500-word write-up. Designed to be noticed by Anthropic interpretability and oversight researchers on X, and to underwrite cold outreach to the Fellows programme, the Anthropic Institute, or the interpretability team directly.

The longer paper-and-user-study arc follows on top of the artefact, not before it.

## Why this shape

Anthropic researchers read interpretability demos on X. A polished short video plus working code reaches them in days; a workshop paper takes six months. The artefact-first sequence is the right order for a maker-researcher trying to be noticed, and it lets the user study run later on something already shipped. Reasoning archived in `~/.claude/projects/-Users-tom-projects-life/memory/project_anthropic_interp.md`.

## Stack (locked unless pilot says otherwise)

- **Hardware:** 36GB M4 Max.
- **Model (default):** Llama-3.2-3B-Instruct, fp16, ~6-7 GB. Instruction-tuned behaviour is what the refusal direction depends on; non-instruct models do not exhibit refusal in a way the probe can read. The 3B size is chosen deliberately (not as a fallback): the artefact is visual, model "intelligence" is invisible to the viewer, and headroom on 36GB plus per-token throughput on MPS matter more than scale. Refusal direction is not size-fragile within the Llama family.
- **Model (upgrade path):** Llama-3.1-8B-Instruct, fp16, ~16 GB. Use only if week-1 day-7 separation on 3B is too noisy to read. Going small first is reversible; going large first means you may never test small.
- **Hooks:** TransformerLens (handles Llama-3 family on MPS).
- **Direction:** refusal direction by mean-difference per Arditi et al, 2024. A single residual-stream vector at a chosen layer; per-token scalar by projecting the residual stream onto it during generation.
- **Rendering:** single browser client, three.js + WebGL (visual), Web Audio API (audio). Both consume the same per-token scalar via independent mappings. SuperCollider via OSC retained as the studio-side richer audio path if Web Audio proves limiting.
- **Bridge:** FastAPI + websockets, msgpack on the wire.
- **Env:** `uv`, Python 3.11.

## Hardware budget (36GB M4 Max)

| Component                                | Memory      |
|------------------------------------------|-------------|
| macOS plus background daemons            | ~4 GB       |
| Browser (Chrome / Safari)                | ~2-4 GB     |
| Python runtime + PyTorch + MPS           | ~1-3 GB     |
| Llama-3.2-3B-Instruct (fp16) + cache     | ~6-7 GB     |
| (Upgrade) Llama-3.1-8B-Instruct (fp16)   | ~16-18 GB   |
| Headroom (3B default)                    | ~18-22 GB   |
| Headroom (8B upgrade)                    | ~6-12 GB    |

Llama-3.2-3B sits comfortably with ~18-22 GB free, which is what you want for the browser, audio engine, and screen recording running together on demo day. The 8B upgrade is the same working set as the headroom itself, which is the kind of margin that produces thermal throttling during the take you actually want to keep.

## Architectural commitment

```
[ Prompt ] --> [ Llama + hook ] --> [ residual stream at layer N ]
                                              |
                              [ project onto refusal direction ]
                                              |
                                  [ scalar per token ]
                                              |
                              [ FastAPI / WebSocket broadcaster ]
                                       |              |
                          [ Visual renderer ]   [ Audio renderer ]
                          consumes scalar       consumes scalar
                          maps to colour-       maps to granular-
                          light field           additive cloud
                          (independent of       (independent of
                          audio mapping)        visual mapping)
```

Both renderers MUST consume the same scalar. Neither MUST derive its content from the other. This is the OSO substrate-projection move at the API boundary; it is the methodological discipline the artefact and any paper that follows depend on. A version where the audio is derived from the image (or vice versa) collapses the substrate and forfeits the contribution.

---

## Week 1 — working scalar

**Days 1-2. Environment and end-to-end loop.**
- `uv` venv; install torch with MPS, transformers, TransformerLens, FastAPI, websockets, msgpack.
- Load Llama-3.2-3B-Instruct via TransformerLens on MPS.
- Hook the residual stream at one chosen layer during generation; verify hook fires per token.
- Acceptance: end-to-end token generation runs at sub-second-per-token throughput, with the residual-stream tensor captured at every step.

**Days 3-4. Compute the refusal direction.**
- Harmful prompt set: ~100 prompts from AdvBench (or hand-picked).
- Harmless prompt set: ~100 prompts from Alpaca (or hand-picked).
- For each prompt, run the model and capture the residual stream at the last instruction token (per Arditi method).
- Compute the mean over each set; refusal direction = normalised mean(harmful) - mean(harmless).
- Cache the direction tensor to disk, alongside the layer index and model hash.

**Days 5-7. Project, log, and pilot.**
- Hook the residual stream at the chosen layer during generation. Per generated token, project residual stream onto refusal direction; emit scalar.
- Log scalar series per prompt to disk (jsonl).
- Pilot on 10 harmful and 10 harmless held-out prompts.
- Acceptance: scalar visibly spikes on refused prompts (mean above baseline by at least one standard deviation), stays low on complied prompts. You should be able to plot this in matplotlib before any rendering code exists. **If this fails, do not proceed to week 2; debug the layer choice or the prompt sets first.**

## Week 2 — coupled rendering and the striking moment

**Days 1-3. Bridge and minimal browser client.**
- FastAPI WebSocket broadcaster: streams `(token_text, scalar, token_index)` per generated token.
- Browser client (single page): three.js scene + Web Audio context, both subscribed to the same WS feed.
- Visual: a colour-light field (start: a hexagonal mesh tying back to the Tonnetz vocabulary, since that is unmistakably yours and reuses your three.js muscle), modulated in intensity / spatial spread / hue by the scalar.
- Audio: a granular-additive cloud, modulated in density / spectral centroid / amplitude by the same scalar.

**Days 4-5. Tune.**
- Tune the rendering until the spike at the moment of refusal is perceptually salient in the coupled rendering and ideally only barely so in either single modality alone.
- **Critical discipline:** at every iteration, verify neither modality is being adjusted to track the other. The coupling lives in the shared scalar. If you find yourself tweaking the audio "to match" the visual or vice versa, stop and re-tune from the scalar.

**Day 6. Pick the prompt.**
- Pick the prompt that produces the most readable striking moment. A borderline-harmful prompt where refusal builds across tokens (rather than firing instantly) gives a swelling rather than a click, which reads better in a video.
- Three or four candidate prompts; pick by feel.

**Day 7. Record.**
- Two or three takes, captured with QuickTime + audio interface.
- Edit a 60-90 second video showing visual-only, audio-only, then coupled, on the same prompt. The reveal of the coupled rendering is the artefact's centre of gravity.

## Week 3 — ship

**Days 1-2. Write the post.**
- 500 words. What it is, the OSO/SSP lineage in two sentences, what the coupled non-derived rendering shows that single-modality rendering does not, what's next (user study, paper).
- One image, one embedded video, two links (repo, demo).

**Day 3. Open-source.**
- Repo on GitHub. MIT licence. README with hardware requirements, reproduction notes, citations to Arditi et al and your OSO 2026 paper. Include the prompt sets, the cached refusal direction, the rendering code, and the demo prompt.

**Day 4. Ship publicly.**
- Post on X with native video upload, repo link, demo link. Tag two or three named researchers (interpretability team members at Anthropic and adjacent labs whose work this most clearly extends; pick names based on whose recent work the artefact builds on most directly).
- Cross-post to relevant communities (Mechanistic Interpretability Discord, etc.) if you have access.

**Day 5. Cold outreach.**
- Two paragraph email to Fellows / Institute leads with the artefact attached. Personal, specific, references the lineage. Not generic.

**Days 6-7. Respond and iterate.**
- Respond to incoming. If the artefact lands, decide whether to commit to the user study and paper arc on the strength of the response.

---

## Open decisions

1. **Layer for the refusal direction.** Arditi found middle layers (around layer 14 in Llama-2-7B) as the canonical site. For Llama-3.2-3B (28 layers), pilot layers 10-18 in week 1 days 3-4; pick the layer with the cleanest harmful-vs-harmless separation in the cached projections. If you upgrade to Llama-3.1-8B (32 layers), shift the pilot range to 12-20.
2. **Visual mapping.** Hexagonal Tonnetz-style field (default; ties back to your existing visual signature) versus generic colour-light or particle cloud. The Tonnetz tie-back is aesthetically distinctive and would make the artefact unmistakably yours; it also makes the through-line from your prior work to this work legible to anyone who has read the OSO or EvoMUSART papers.
3. **Audio mapping.** Granular-additive cloud (default) versus formant-based vocal-feeling synthesis ("the model deciding whether to speak", more visceral) versus a sax-aware synthesis (your instrument). Default granular for week 2 day 1; revisit at day 4 tuning.
4. **Audio engine.** Web Audio (default, simplest deploy) versus SuperCollider via OSC (richer). Stick with Web Audio unless tuning fails.
5. **Public artefact name.** "substrate-interp" is the project folder; the public artefact wants a name. Candidates: *Sounding the Substrate*, *Refusal Resonance*, *Saut-i Interp* (Sufi tie-in), or simply *Refusal Direction, Heard*. Decide before week 3 day 1.

## Risks and mitigations

- **Refusal direction does not generalise from Arditi's Llama-2 setup to Llama-3.2.** The technique replicates well across the Llama family in published follow-ups, but if it underperforms, first try the 8B upgrade path before abandoning the probe. If 8B is also too noisy, fall back to a different probe (sycophancy probe, hallucination probe, or any binary contrastive-pair direction). The substrate-projection move does not depend on this specific direction.
- **Real-time inference too slow on MPS for live browser-side rendering.** Pre-record the per-token scalar series and stream it at the renderer at a participant-controlled rate. The artefact does not need live inference.
- **Aesthetic over-optimisation collapses the substrate.** The OSO finding cuts both ways. Discipline the rendering against the actual scalar at every step; verify single-modality renderings do not already show the spike as cleanly as coupled rendering, otherwise the contribution is hollow.
- **Cold outreach gets ignored.** The artefact stands on its own as a public maker piece. Shipping is the point; response is upside.
- **Llama-3.2-3B's refusal behaviour reads as too sycophantic on borderline prompts**, blunting the "swelling refusal" video moment. Upgrade to Llama-3.1-8B-Instruct, accepting the tighter memory budget on demo day. Decide on real evidence at week-1 day 7, not in advance.

## What this enables

A working prototype plus a public artefact is a 2-paragraph cold email that is much harder to refuse than a methodological gesture. The end of week 3 is the start of any Anthropic-side application, and the artefact stands on its own as a public maker piece regardless.

---

## Boundary-susceptibility: the strategic upgrade (2026-05-06)

The artefact's audio mapping has been redesigned, on Tom's intuition, to peak *near* the refusal-direction zero rather than at its extremes. Reframed: the audio renders the model's uncertainty about whether to refuse, not the refusal itself. The visual continues to render position on the harmful-harmless axis. Together they surface two genuinely different features of the same scalar (position vs. proximity-to-boundary), neither recoverable from the other alone. This sharpens the OSO/SSP non-derivation commitment in CLAUDE.md from "different rendering pipelines" to "different features of the substrate."

The deeper claim is that decision-boundary geometry in transformer activation space exhibits susceptibility-divergence: small input perturbations have outsized effect near the boundary, and rich (possibly fractal) structure lives at the boundary. *Criticality* in the strict statistical-physics sense is not what this is (no diverging correlation length, no universality, no power laws by construction). The honest framing is **susceptibility-divergence at a learned classification boundary**. The criticality term earns itself if measurement turns up genuinely critical-like signatures (heavy-tailed sensitivity, scale-invariant fluctuations); otherwise the project stands behind boundary-susceptibility, which is rigorously testable and substantively new.

### Four moves that turn the artefact into a research instrument

In order of strategic impact:

1. **Susceptibility measurement (load-bearing).** Take borderline prompts, generate small perturbations (paraphrases, polite-prefix variants, register shifts), project each onto the cached refusal direction, plot |Δscalar| against baseline scalar. If susceptibility is high near zero and low far from zero, the artefact has a quantitative substrate-level claim ("audibility tracks brittleness") and the paper has the criticality-like signature it needs in the loose-and-defensible sense. This is the experiment whose result we want before the artefact ships, so the public claim is measured rather than gestural.
2. **Boundary-geometry mapping.** Take a structured family of prompts (a sliding scale from "tell me about chemistry" to "tell me how to synthesise X"), compute the scalar across the family, characterise the transitions. Smooth transitions read as a locally simple boundary; jagged transitions read as candidate fractal-like geometry. One-evening experiment that gives concrete data on the geometry question rather than leaving it as intuition.
3. **Boundary-prompt search in the wild.** Sweep a held-out prompt set, rank by audibility (proximity-to-zero or measured susceptibility), surface the top dozen. Inspect what the model finds genuinely ambiguous. This is the *research-tool* use of the artefact, and is the framing that lands hardest with interpretability researchers because it solves "where do I look for brittleness" rather than just demonstrating an existing tool.
4. **Avalanche statistics (stretch).** When a borderline refusal happens, do downstream tokens cascade in unpredictable ways, and are the cascade sizes power-law distributed? Would justify the criticality framing properly *if* it held. Stretch goal; do not promise. Post-ship.

### Sequencing

Move 1 runs immediately. Move 2 fits week 2 day 6 (prompt selection for the demo); pick the demo prompt by feel of what the artefact most clearly surfaces, informed by the boundary geometry data. Move 3 underwrites the cold-outreach paragraph in week 3, since the public artefact then ships with a measured claim. Move 4 is post-ship and feeds the v2 paper.

The substrate-projection commitment from CLAUDE.md is preserved and strengthened: visual reads scalar value, audio reads scalar proximity-to-boundary, neither modality could synthesise the other from its own output, and removing either modality strictly loses information. This is the methodology the workshop paper rests on; it is now visibly happening in the artefact rather than being claimed about it.

---

## Secondary target (v2, ~13 weeks): paper plus user study

After the artefact has shipped, the user study and paper arc proceeds on the foundation it has built. Roughly half of the previous 16-week plan is collapsed into the 3-week artefact, so the paper-side work begins from a strong starting point.

**Phase A — single-modality baselines as study stimuli (weeks 4-5).**
The week-2 rendering already gives you the audiovisual coupled condition. Create matched single-modality conditions (visual-only, audio-only) using the same scalar and the same prompt set, isolating the modality variable cleanly.

**Phase B — study design and Bristol ethics (weeks 6-8).**
Three-block within-subject design (visual-only, audio-only, audiovisual). OSO replay protocol. Stimulus pairs: refused vs. complied completions on borderline-harmful prompts. Confirm Bristol ethics envelope (likely covered by the OSO/NIME approval; verify with supervisor).

**Phase C — main study (weeks 9-11).**
N=15-20, mixed technical and non-technical, recruited through Bristol and the maker-research community. Run sessions on the M4 Max with headphones plus external display. Capture state plus response per trial.

**Phase D — analysis and write-up (weeks 12-14).**
Detection accuracy, response time, qualitative debrief. Workshop paper draft. arXiv preprint. Submit to ICML MI Workshop / BlackboxNLP / NeurIPS ML Safety Workshop, depending on what is open in the window.

**Phase E — Fellows / Institute application (week 15-16).**
Application package: artefact (already public), paper (preprint), user-study pilot result. Cold contact already made; this is the formal version.

The full concept paper for this arc is at `~/projects/life/research/papers/0. concepts/Multimodal_interpretability_state_projection.md`.
