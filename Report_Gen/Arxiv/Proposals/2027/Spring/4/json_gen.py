import json
import os
import shutil


def save_to_json(data, output_file_path):
    with open(output_file_path, 'w') as output_file:
        json.dump(data, output_file, indent=2)


data_to_save = \
    {
        # -----------------------------------------------------------------------------------------------------------------------
        "Version":
            """4""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Year":
            """2027""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Semester":
            """Spring""",
        # -----------------------------------------------------------------------------------------------------------------------
        "project_name":
            """DiffuGap: What Do Diffusion Language Models Gain and Lose Compared with Their Autoregressive Twins? A Matched-Pair Study of Reversal, Infilling, Planning, Hallucination, and Parallel-Decoding Trade-offs""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Objective":
            """
            Masked diffusion language models (dLLMs) such as LLaDA (Nie et al., 2025) and Dream 7B (Ye et
            al., 2025) generate text by iteratively un-masking many tokens in parallel instead of writing
            left to right. They are claimed to offer faster parallel decoding, bidirectional context (which
            should help infilling and the "reversal curse"), and better global planning. Commercial dLLMs
            (Mercury, Gemini Diffusion) now exist. But most comparisons between dLLMs and autoregressive
            (AR) models are confounded: different pretraining data, different sizes, different
            instruction tuning, and decoding settings tuned differently per paper.

            This project uses a rare natural experiment: Dream-7B was initialized from Qwen2.5-7B and then
            trained with a diffusion objective. Dream vs. Qwen2.5 is therefore a near-matched *twin pair*
            that shares most of its knowledge, so differences in behavior can be attributed largely to the
            generation paradigm. The team adds a second, fully controlled pair by fine-tuning the same small
            base model both autoregressively and with a masked-diffusion objective on identical data.
            Everything runs on a single AWS g5.2xlarge (1x NVIDIA A10G, 24 GB VRAM).

            Key Objectives:
            1. Establish two matched pairs: (P1) Dream-v0-Instruct-7B vs. Qwen2.5-7B-Instruct (inference),
               and (P2) a small model (e.g., Qwen2.5-0.5B or SmolLM2-360M) fine-tuned on the same data with
               an AR objective vs. an MDLM-style diffusion objective (training). LLaDA-8B-Instruct vs.
               Llama-3-8B-Instruct is included as an unmatched reference pair.
            2. Compare them on five capability probes where theory predicts a dLLM advantage or
               disadvantage: reversal relations, text and code infilling, constraint satisfaction and
               planning (Sudoku, Countdown), factual hallucination, and multi-step math reasoning.
            3. Map the speed-quality frontier of parallel decoding: quality vs. tokens-per-step,
               remasking strategy (random, low-confidence, entropy), and block length, with wall-clock and
               energy measured on the same GPU.
            4. Measure calibration and uncertainty: do dLLMs' per-token confidences predict correctness as
               well as AR log-probabilities do?
            5. Release DiffuGap: the evaluation harness, matched-pair results, the small P2 checkpoints, and
               a guideline table on when a dLLM is the better choice.
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Dataset":
            """
            All datasets are public. Each capability probe has an automatic metric.

            PROBE 1 -- REVERSAL CURSE:
            1. Reversal-curse celebrity parent/child dataset (Berglund et al., 2023):
               https://github.com/lukasberglund/reversal_curse
            2. A synthetic fictitious-fact set (A is B -> ask B is ?) used to fine-tune the P2 pair, so the
               facts are guaranteed to be unseen in pretraining

            PROBE 2 -- INFILLING:
            3. HumanEval-Infilling (Bavarian et al., 2022), single-line and multi-line:
               https://github.com/openai/human-eval-infilling
            4. ROCStories (Mostafazadeh et al., 2016) middle-sentence infilling, scored by an NLI coherence
               model and human spot checks

            PROBE 3 -- CONSTRAINTS & PLANNING:
            5. Sudoku (4x4 and 9x9) and Countdown puzzles (as used in d1, Zhao et al., 2025), generated with
               fixed seeds and verified automatically
            6. CommonGen (Lin et al., 2020) -- generate a sentence that uses all given concepts; coverage is
               checked automatically: https://huggingface.co/datasets/allenai/common_gen

            PROBE 4 -- HALLUCINATION & FACTUALITY:
            7. TruthfulQA (Lin et al., 2022) generation and MC; HaluEval QA (Li et al., 2023)
            8. PopQA (Mallen et al., 2023) -- long-tail entity questions, binned by entity popularity

            PROBE 5 -- REASONING & GENERAL:
            9. GSM8K, MATH-500, HumanEval, MMLU subset -- the standard suite via lm-evaluation-harness, as a
               sanity check that the twin pair has similar general ability

            P2 TRAINING DATA:
            10. A fixed ~50-100M-token instruction/text mix (e.g., a FineWeb-Edu sample plus the
                fictitious-fact set) used identically for the AR and diffusion fine-tunes
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Rationale":
            """
            Diffusion language models are one of the fastest-moving areas in generative AI. MDLM (Sahoo et
            al., 2024) and SEDD (Lou et al., 2024, ICML best paper) made discrete diffusion competitive at
            small scale; LLaDA (Nie et al., 2025) scaled it to 8B and claimed to fix the reversal curse;
            Dream 7B (Ye et al., 2025) adapted Qwen2.5 into a dLLM; Fast-dLLM (Wu et al., 2025) and many
            2026 papers push parallel decoding speed; d1 (Zhao et al., 2025) added RL for reasoning.
            Prabhudesai et al. (2025) argue diffusion beats AR when data is limited.

            Yet 2026 re-evaluations raise doubts: results depend heavily on step count and block length,
            "parallel" decoding is often nearly left-to-right in practice, robustness advantages are
            task-specific, and efficiency claims are often reported without matched quality checks. No study
            uses a matched twin pair plus a fully controlled small pair to separate what the *paradigm*
            does from what the *training recipe* does.

            WHY THIS PROJECT IS TIMELY AND PUBLISHABLE:
            - The Dream/Qwen twin pair and the controlled P2 pair give the cleanest AR-vs-diffusion
              comparison available.
            - Each probe tests a specific theoretical claim (bidirectionality -> reversal/infilling;
              global denoising -> constraints/planning), so every result is interpretable.
            - The speed-quality frontier with measured energy on one GPU is directly useful to
              practitioners deciding whether to deploy a dLLM.
            - Feasible: 7-8B inference in bf16/4-bit fits on an A10G; P2 training uses sub-1B models.
            - Venues: NeurIPS / ICLR / ICML (main or generative-model workshops), COLM, ACL/EMNLP Findings,
              TMLR.
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Approach":
            """
            PHASE 1: SETUP & SANITY (Weeks 1-3)

            [Week 1: Environment]
            - Install transformers, the official LLaDA and Dream generation code, Fast-dLLM (KV-cache and
              parallel decoding for dLLMs), lm-evaluation-harness, vLLM for the AR twins
            - Repository: models/, decoding/, probes/, training/, metrics/, analysis/

            [Week 2: Unified Harness]
            - One generate() interface for AR and dLLM models with identical prompts, max length, and
              stopping rules; GPU power logging via NVML for energy per answer

            [Week 3: General Sanity Suite]
            - GSM8K, MATH-500, HumanEval, MMLU subset for all models -- confirms the twins have comparable
              general ability before probing specific capabilities


            PHASE 2: CONTROLLED SMALL PAIR (Weeks 4-6)

            [Week 4: Data & Objectives]
            - Build the fixed training mix and fictitious-fact set; implement the MDLM masked-diffusion loss
              on top of the same small base (AR -> diffusion adaptation, as in Dream / DiffuLLaMA)

            [Weeks 5-6: Training]
            - Train P2-AR and P2-Diffusion with matched tokens, steps, optimizer, and learning-rate schedule;
              2 seeds each; track validation loss / ELBO


            PHASE 3: CAPABILITY PROBES (Weeks 7-10)

            [Week 7: Reversal Curse]
            - Forward vs. reverse accuracy on the celebrity set (P1) and on the fictitious facts (P2)

            [Week 8: Infilling]
            - HumanEval-Infilling pass@1 and ROCStories infilling; AR twins use fill-in-the-middle
              prompting (prefix/suffix rearrangement) for a fair comparison

            [Week 9: Constraints & Planning]
            - Sudoku, Countdown, CommonGen coverage; analyze the order in which the dLLM un-masks tokens
              (does it fill constrained positions first?)

            [Week 10: Hallucination & Calibration]
            - TruthfulQA, HaluEval, PopQA by popularity bin; Expected Calibration Error using AR
              log-probabilities vs. dLLM un-masking confidences


            PHASE 4: SPEED-QUALITY FRONTIER (Week 11)

            - Sweep tokens-per-step (1, 2, 4, 8), total steps, block length, and remasking strategy on
              GSM8K, HumanEval, and Sudoku; record accuracy, latency, tokens/sec, and joules per answer
            - Measure "effective parallelism": how far the actual un-masking order departs from
              left-to-right (rank correlation)


            PHASE 5: HYPOTHESIS TESTING (Weeks 12-13)

              H1: The diffusion twin answers reverse-direction questions significantly better than its AR
                  twin on facts learned in only one direction (P2) -- but the advantage is small on
                  real-world celebrity facts (P1), where both directions appear in pretraining.
              H2: dLLMs beat their AR twins on infilling and hard-constraint tasks (Sudoku, CommonGen
                  coverage) but not on left-to-right reasoning (GSM8K/MATH).
              H3: Quality drops sharply once more than ~2-4 tokens are decoded per step on reasoning tasks,
                  so at matched quality the dLLM's wall-clock/energy advantage over a KV-cached AR twin is
                  much smaller than reported at default settings.
              H4: dLLM token confidences are worse calibrated than AR log-probabilities, and hallucination
                  rates on long-tail PopQA entities are not lower for the diffusion twin.
            - Statistics: paired bootstrap per item, McNemar tests, seed variance for P2, Holm correction


            PHASE 6: PAPER & RELEASE (Weeks 14-15)

            [Week 14: Paper]
            1. Introduction: what does the generation paradigm alone change?
            2. Related Work: MDLM, SEDD, LLaDA, Dream, Fast-dLLM, d1, reversal curse
            3. Matched-pair design and probes
            4. Results by probe (H1, H2, H4)
            5. Speed-quality-energy frontier (H3)
            6. When to choose a dLLM: guideline table

            [Week 15: Release]
            - DiffuGap harness (one command per probe), P2 checkpoints on HuggingFace, all outputs and
              metrics, notebooks; final presentation
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Timeline":
            """
            Week 1:    Environment, model downloads, decoding code for dLLMs and AR twins
            Week 2:    Unified generation harness with energy logging
            Week 3:    General sanity suite (GSM8K, MATH-500, HumanEval, MMLU)
            Week 4:    P2 training data, fictitious facts, MDLM objective
            Week 5:    P2-AR and P2-Diffusion training (seed 1)
            Week 6:    P2 training (seed 2), validation
            Week 7:    Probe 1: reversal curse
            Week 8:    Probe 2: code and text infilling
            Week 9:    Probe 3: Sudoku, Countdown, CommonGen; un-masking order analysis
            Week 10:   Probe 4: hallucination and calibration
            Week 11:   Speed-quality-energy frontier sweep
            Week 12:   Hypothesis tests H1-H4
            Week 13:   Statistics, ablations, figures
            Week 14:   Research paper draft
            Week 15:   Code, checkpoints, and results release; final presentation

            TOTAL: 15 weeks (one semester)

            KEY MILESTONES:
            - Week 3:  Twin pairs confirmed comparable on general ability
            - Week 6:  Controlled small pair trained
            - Week 10: All four capability probes complete
            - Week 11: Speed-quality-energy frontier mapped
            - Week 13: H1-H4 resolved
            - Week 15: Paper submitted; DiffuGap released

            DELIVERABLES:
            - Matched-pair AR vs. diffusion results on five capability probes
            - A controlled small AR/diffusion pair trained on identical data
            - Speed-quality-energy frontier and a dLLM selection guideline table
            - Paper draft, code, checkpoints, and notebooks
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Expected Number Students":
            """
            RECOMMENDED: 2-3 students

            Student 1: Models, Decoding & Efficiency
            - Responsibilities: unified harness, dLLM decoding strategies, Fast-dLLM integration,
              speed-quality-energy sweep, un-masking order analysis
            - Skills: PyTorch, HuggingFace, GPU profiling

            Student 2: Training & Capability Probes
            - Responsibilities: P2 AR/diffusion training, reversal/infilling/constraint/hallucination
              probes, calibration, statistics
            - Skills: PyTorch training loops, NLP evaluation, statistics

            SHARED: hypothesis testing, paper writing, release, presentation

            FOR 3 STUDENTS (optional):
            Student 3: Extension to LLaDA-8B and newer dLLMs; RL fine-tuning (d1-style) of the small
            diffusion model on Sudoku/Countdown; visualization of the denoising process
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Research Contributions":
            """
            1. EMPIRICAL:
            - Matched-pair evidence on what diffusion vs. autoregressive generation changes (reversal,
              infilling, constraints, hallucination, calibration)
            - A speed-quality-energy frontier measured on one consumer-class datacenter GPU

            2. METHODOLOGICAL:
            - Twin-pair design (Dream vs. Qwen2.5) plus a fully controlled small pair trained on identical
              data
            - "Effective parallelism" metric for how far dLLM decoding departs from left-to-right

            3. ARTIFACTS:
            - DiffuGap harness, P2 checkpoints, outputs, and guideline table

            PUBLICATION VENUES:
            - NeurIPS / ICLR / ICML (main or workshops on generative models / efficient inference)
            - COLM, ACL / EMNLP Findings, TMLR
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Possible Issues":
            """
            1. dLLM Inference Is Slow Without Caching:
            - ISSUE: Naive dLLM sampling recomputes full attention every step
            - SOLUTION: Fast-dLLM block-wise KV cache; limit generation length; run the largest sweeps on
              subsets

            2. Twins Are Not Perfectly Matched:
            - ISSUE: Dream received extra training data after Qwen2.5 initialization
            - SOLUTION: Report the general sanity suite to quantify the gap; rely on P2 for causal claims

            3. P2 Training Budget:
            - ISSUE: Diffusion objectives often need more tokens to converge
            - SOLUTION: Adapt from a pretrained AR base (cheap) rather than training from scratch; report
              learning curves for both objectives at matched tokens

            4. Fair Infilling Comparison:
            - SOLUTION: Use FIM-style prompting for AR twins and report both with and without it

            5. Memory:
            - SOLUTION: 7-8B in bf16 (~16 GB) or 4-bit; P2 models under 1B fit easily for training

            6. Library Drift: pin versions; vendor the official dLLM sampling code
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Additional Resources":
            """
            PRIMARY LIBRARIES / MODELS:
            - LLaDA: https://github.com/ML-GSAI/LLaDA
            - Dream 7B: https://github.com/HKUNLP/Dream
            - Fast-dLLM: https://github.com/NVlabs/Fast-dLLM
            - MDLM: https://github.com/kuleshov-group/mdlm
            - lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness
            - vLLM, transformers, pynvml (energy)

            KEY REFERENCE PAPERS:
            1. Nie, S. et al. (2025). "Large Language Diffusion Models." arXiv:2502.09992. (LLaDA)
            2. Ye, J. et al. (2025). "Dream 7B: Diffusion Large Language Models." arXiv:2508.15487.
            3. Sahoo, S. et al. (2024). "Simple and Effective Masked Diffusion Language Models." NeurIPS.
               arXiv:2406.07524. (MDLM)
            4. Lou, A., Meng, C., Ermon, S. (2024). "Discrete Diffusion Modeling by Estimating the Ratios of
               the Data Distribution." ICML. arXiv:2310.16834. (SEDD)
            5. Wu, C. et al. (2025). "Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV
               Cache and Parallel Decoding." arXiv:2505.22618.
            6. Zhao, S. et al. (2025). "d1: Scaling Reasoning in Diffusion Large Language Models via
               Reinforcement Learning." arXiv:2504.12216.
            7. Gong, S. et al. (2025). "Scaling Diffusion Language Models via Adaptation from
               Autoregressive Models." ICLR. (DiffuLLaMA)
            8. Prabhudesai, M. et al. (2025). "Diffusion Beats Autoregressive in Data-Constrained Settings."
               arXiv:2507.15857.
            9. Berglund, L. et al. (2023). "The Reversal Curse." arXiv:2309.12288.
            10. Bavarian, M. et al. (2022). "Efficient Training of Language Models to Fill in the Middle."
                arXiv:2207.14255.
            11. Lin, S. et al. (2022). "TruthfulQA." ACL. ; Mallen, A. et al. (2023). "When Not to Trust
                Language Models." ACL. (PopQA)
            12. 2026 re-evaluations of dLLM robustness and parallel decoding -- to be reviewed in Week 1.

            REQUIRED LIBRARIES: torch, transformers, accelerate, vllm, lm-eval, datasets, pynvml, pandas,
            scipy, matplotlib, seaborn, jupyter, wandb

            COMPUTE: AWS g5.2xlarge (1x A10G, 24 GB).
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Proposed by": "Dr. Amir Jafari",
        "Proposed by email": "ajafari@gwu.edu",
        "instructor": "Amir Jafari",
        "instructor_email": "ajafari@gwu.edu",
        "collaborator": "",
        "funding_opportunity": "",
        "github_repo": "",
        # -----------------------------------------------------------------------------------------------------------------------
    }


os.makedirs(
    os.getcwd() + os.sep + f'Arxiv{os.sep}Proposals{os.sep}{data_to_save["Year"]}{os.sep}{data_to_save["Semester"]}{os.sep}{data_to_save["Version"]}',
    exist_ok=True)
output_file_path = os.getcwd() + os.sep + f'Arxiv{os.sep}Proposals{os.sep}{data_to_save["Year"]}{os.sep}{data_to_save["Semester"]}{os.sep}{data_to_save["Version"]}{os.sep}'
save_to_json(data_to_save, output_file_path + "input.json")
shutil.copy(__file__, output_file_path)
print(f"Data saved to {output_file_path}")
