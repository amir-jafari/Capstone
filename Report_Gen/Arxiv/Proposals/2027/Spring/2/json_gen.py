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
            """2""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Year":
            """2027""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Semester":
            """Spring""",
        # -----------------------------------------------------------------------------------------------------------------------
        "project_name":
            """Sharpen or Discover? Tracking How Reinforcement Learning with Verifiable Rewards Reshapes the Reasoning Boundary of Small Language Models, Problem by Problem""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Objective":
            """
            Reinforcement learning with verifiable rewards (RLVR) -- GRPO and its variants, as popularized
            by DeepSeek-R1 -- is the main recipe behind today's reasoning models. A central open question is
            what RLVR actually teaches. One camp (Yue et al., 2025) finds that RLVR only *sharpens* the
            base model: pass@1 goes up, but at large k (pass@256) the base model solves as many or more
            problems, so the "reasoning boundary" shrinks. Another camp (ProRL, Liu et al., 2025; Wen et
            al., ICLR 2026 with CoT-Pass@k) argues that long or well-designed RLVR *discovers* genuinely new
            solutions. The disagreement persists partly because most studies report aggregate pass@k
            curves at the end of training, and partly because many use Qwen models whose pretraining may
            already contain the benchmarks (Shao et al., 2025, "Spurious Rewards").

            This project settles the question at small scale with a problem-level lens. Instead of
            comparing two curves, the team tracks every evaluation problem through training and classifies
            its fate: problems the base model could never solve that become solvable ("discovered"),
            problems that were solvable only at high k and become reliable ("sharpened"), and problems that
            were solvable and become unsolvable ("forgotten"). All training uses 0.5-1.7B models with
            LoRA/full fine-tuning on a single AWS g5.2xlarge (1x NVIDIA A10G, 24 GB VRAM).

            Key Objectives:
            1. Train GRPO (and the Dr. GRPO / DAPO variants) on three small base models from different
               families -- Qwen2.5-Math-1.5B, Llama-3.2-1B-Instruct, and OLMo-2-1B -- to separate genuine
               RLVR effects from Qwen-specific contamination effects.
            2. Evaluate checkpoints every N steps with pass@k for k = 1..256 (unbiased estimator), and with
               CoT-verified pass@k (the answer is right *and* the reasoning is judged valid).
            3. Build a problem-level "flow" analysis (a Sankey of solvable-set transitions) and quantify
               Discovered / Sharpened / Forgotten rates over training.
            4. Use procedurally generated tasks with controllable difficulty (Reasoning Gym) to place
               problems precisely *outside* the base model's boundary and test whether RLVR can ever reach
               them, removing contamination as an explanation.
            5. Test two interventions that should protect the boundary -- a pass@k-style reward and an
               entropy-preserving objective -- and measure whether they reduce "Forgotten" without lowering
               pass@1.
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Dataset":
            """
            All data is public. Training and evaluation are kept strictly separate.

            TRAINING DATA:
            1. MATH training split (Hendrycks et al., 2021), levels 3-5:
               https://huggingface.co/datasets/EleutherAI/hendrycks_math
            2. GSM8K train (Cobbe et al., 2021): https://huggingface.co/datasets/openai/gsm8k
            3. Reasoning Gym (Stojanovski et al., 2025) -- 100+ procedurally generated, automatically
               verifiable reasoning tasks (arithmetic, algebra, logic puzzles, graph problems, games) with
               a difficulty knob: https://github.com/open-thought/reasoning-gym

            EVALUATION DATA (never trained on):
            4. MATH-500 (Lightman et al., 2023): https://huggingface.co/datasets/HuggingFaceH4/MATH-500
            5. AMC 2023, AIME 2024 and AIME 2025 (small but standard; AIME 2025 post-dates most base model
               cutoffs, which helps rule out memorization)
            6. Minerva Math and OlympiadBench subsets (as used in Yue et al., 2025)
            7. Held-out Reasoning Gym tasks and held-out difficulty levels, generated fresh with new seeds
               so they cannot be memorized

            VERIFIERS:
            - math-verify (HuggingFace) for symbolic answer equivalence; Reasoning Gym's built-in scorers
            - CoT validity judge: a larger local model (Qwen2.5-7B/14B-Instruct, 4-bit) scores whether each
              correct-answer reasoning chain is valid; calibrated against ~200 human-checked chains

            PREPARATION:
            - Deduplicate evaluation problems against training sets (n-gram overlap check)
            - Generate the Reasoning Gym "boundary set": for each base model, problems at difficulty levels
              where base pass@256 is 0, plus matched controls just inside the boundary
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Rationale":
            """
            RLVR is arguably the most important training technique of 2025-2026, yet its mechanism is
            contested. Yue et al. (2025) showed that across model families and RL algorithms the base
            model's pass@k overtakes the RL model's at large k, implying RLVR narrows rather than expands
            what the model can solve. Later work pushed back: ProRL (Liu et al., 2025) reported expansion
            with prolonged training and KL control; Wen et al. (ICLR 2026) argued that pass@k rewards lucky
            guesses and that CoT-Pass@k shows real gains; and 2026 work on diversity collapse found that
            training both discovers new problems and loses old ones, with the net effect depending on
            training length. Shao et al. (2025) added a twist: on Qwen models even random rewards improve
            math scores, suggesting that some reported "learning" is elicitation of memorized skills.

            The missing piece is a careful, multi-family, problem-level accounting with contamination-free
            tasks. Aggregate curves hide the fact that "pass@256 stayed the same" can mean "nothing changed"
            or "50 problems were discovered and 50 forgotten". This project measures those flows directly.

            WHY THIS PROJECT IS TIMELY AND PUBLISHABLE:
            - It addresses one of the most debated questions in LLM reasoning research with a cleaner
              measurement than prior work.
            - Procedurally generated out-of-boundary problems give a contamination-proof test that the
              existing studies lack.
            - Small models (0.5-1.7B) make many full training runs affordable on one GPU, so the project can
              run multiple seeds -- something most RLVR papers skip.
            - Any outcome is publishable: confirming "sharpen only" at small scale, finding real discovery
              on synthetic tasks, or showing that interventions trade pass@1 for coverage.
            - Venues: NeurIPS/ICLR/ICML (main or workshops on reasoning and RL for LLMs), COLM, TMLR.
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Approach":
            """
            PHASE 1: SETUP & BASE-MODEL BOUNDARY (Weeks 1-3)

            [Week 1: Environment]
            - Install TRL (GRPOTrainer) with vLLM generation, or verl / Unsloth if faster on the A10G;
              math-verify; Reasoning Gym; repository: training/, eval/, boundary/, analysis/
            - Reproduce a short GRPO run on Qwen2.5-0.5B-Instruct + GSM8K as a smoke test

            [Week 2: Base-Model pass@k]
            - For each base model, sample 256 completions per evaluation problem (vLLM, temperature 0.6-1.0)
              and compute unbiased pass@k (Chen et al., 2021) for k = 1, 2, 4, ..., 256
            - Store every completion: these are reused later for the CoT validity judge and flow analysis

            [Week 3: Boundary Set & CoT Judge]
            - Build the Reasoning Gym boundary set (base pass@256 = 0) and matched in-boundary controls
            - Calibrate the CoT validity judge on ~200 human-checked chains; report agreement


            PHASE 2: RLVR TRAINING SWEEP (Weeks 4-8)

            [Week 4: GRPO on Qwen2.5-Math-1.5B]
            - Standard GRPO with binary correctness reward on MATH + GSM8K; LoRA (rank 64) or full FT if
              memory allows; save checkpoints every 50 steps

            [Week 5: Variants]
            - Dr. GRPO (length-unbiased) and DAPO (clip-higher, dynamic sampling) on the same model;
              3 seeds for the main GRPO configuration

            [Week 6: Other Families]
            - Repeat GRPO on Llama-3.2-1B-Instruct and OLMo-2-1B (non-Qwen controls for contamination);
              random-reward control run (Shao et al., 2025) on each family

            [Week 7: Synthetic-Task RL]
            - Train on Reasoning Gym tasks with a curriculum that includes the boundary set, to test
              whether RLVR can reach problems with base pass@256 = 0

            [Week 8: Interventions]
            - Pass@k-style reward (reward the group if any sample is correct) and an entropy-preserving
              objective (entropy bonus or clip-higher) on the main model


            PHASE 3: CHECKPOINT EVALUATION & FLOW ANALYSIS (Weeks 9-11)

            [Week 9: Checkpoint Evaluation]
            - pass@k (k up to 256) and CoT-pass@k for every saved checkpoint; to keep cost down, use k=256
              only on every 4th checkpoint and k <= 32 elsewhere

            [Week 10: Problem-Level Flow]
            - Classify every problem at every checkpoint as Unsolvable / Rare (pass@256 > 0, pass@1 < 0.1) /
              Reliable; compute transition matrices and Sankey diagrams base -> mid -> final
            - Rates: Discovered (Unsolvable -> solvable), Sharpened (Rare -> Reliable), Forgotten
              (solvable -> Unsolvable)

            [Week 11: Diversity Diagnostics]
            - Per-problem answer entropy, number of distinct correct solution strategies (embedding
              clustering of correct chains), and token entropy over training


            PHASE 4: HYPOTHESIS TESTING (Weeks 12-13)

              H1: On public math benchmarks, RLVR's net change in pass@256 is near zero for all three
                  families, but the problem-level flow shows non-trivial Discovered and Forgotten rates that
                  cancel out (aggregate curves hide churn).
              H2: The Discovered rate is significantly higher on Qwen than on Llama/OLMo, and the random-
                  reward control recovers a large part of Qwen's gain -- i.e., part of "discovery" is
                  elicitation of pretraining knowledge.
              H3: On contamination-free Reasoning Gym boundary problems, standard GRPO discovers few or none;
                  a curriculum that starts just inside the boundary discovers significantly more.
              H4: Pass@k rewards and entropy preservation reduce the Forgotten rate without a significant
                  pass@1 loss.
            - Statistics: McNemar tests for paired per-problem transitions, bootstrap CIs across seeds and
              problems, mixed-effects models with problem difficulty as a covariate


            PHASE 5: PAPER & RELEASE (Weeks 14-15)

            [Week 14: Paper]
            1. Introduction: the sharpen-vs-discover debate
            2. Related Work: GRPO/DAPO/Dr. GRPO, Yue et al., ProRL, CoT-Pass@k, spurious rewards
            3. Method: problem-level flow analysis and the contamination-free boundary set
            4. Results: H1-H4 across three families
            5. Practical recommendations for RLVR on small models

            [Week 15: Release]
            - Code (one config per run), all checkpoints' pass@k tables, the 256-sample completion archive,
              the boundary-set generator, and notebooks; final presentation
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Timeline":
            """
            Week 1:    Environment, GRPO smoke test on a 0.5B model
            Week 2:    Base-model pass@k (k up to 256) for three families
            Week 3:    Reasoning Gym boundary set; CoT validity judge calibrated
            Week 4:    GRPO on Qwen2.5-Math-1.5B with checkpoints
            Week 5:    Dr. GRPO and DAPO variants; 3 seeds of main config
            Week 6:    Llama-3.2-1B and OLMo-2-1B runs; random-reward controls
            Week 7:    RLVR on Reasoning Gym with boundary curriculum
            Week 8:    Pass@k reward and entropy-preserving interventions
            Week 9:    Checkpoint pass@k and CoT-pass@k evaluation
            Week 10:   Problem-level flow analysis (Discovered / Sharpened / Forgotten)
            Week 11:   Diversity and entropy diagnostics
            Week 12:   Hypothesis tests H1-H4
            Week 13:   Statistics across seeds, figures, ablations
            Week 14:   Research paper draft
            Week 15:   Code and data release, final presentation

            TOTAL: 15 weeks (one semester)

            KEY MILESTONES:
            - Week 3:  Base-model boundaries measured for all families
            - Week 8:  All training runs finished
            - Week 11: Flow analysis complete
            - Week 13: H1-H4 resolved
            - Week 15: Paper submitted and artifacts released

            DELIVERABLES:
            - A problem-level flow analysis of RLVR across three model families
            - A contamination-free boundary benchmark built on Reasoning Gym
            - Evidence on whether pass@k rewards/entropy preservation protect the reasoning boundary
            - Paper draft, code, checkpoints' evaluation tables, and notebooks
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Expected Number Students":
            """
            RECOMMENDED: 2-3 students

            Student 1: RL Training
            - Responsibilities: GRPO/Dr. GRPO/DAPO training, interventions, curriculum on Reasoning Gym,
              checkpoint management, GPU scheduling
            - Skills: PyTorch, TRL/verl, RL basics, LoRA

            Student 2: Evaluation & Analysis
            - Responsibilities: pass@k sampling pipeline, CoT validity judge, boundary-set construction,
              flow analysis, statistics
            - Skills: vLLM, statistics, data visualization

            SHARED: hypothesis testing, paper, release, presentation

            FOR 3 STUDENTS (optional):
            Student 3: Diversity & Contamination Analysis -- solution-strategy clustering, contamination
            checks, random-reward controls, figures
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Research Contributions":
            """
            1. EMPIRICAL:
            - Problem-level evidence on whether RLVR discovers or only sharpens, across three model families
              and multiple seeds
            - A contamination-controlled test using procedurally generated out-of-boundary problems

            2. METHODOLOGICAL:
            - Discovered / Sharpened / Forgotten flow analysis as a replacement for aggregate pass@k curves
            - A boundary-set construction recipe reusable by other RLVR studies

            3. PRACTICAL:
            - Evidence on whether pass@k rewards and entropy preservation are worth using on small models

            PUBLICATION VENUES:
            - NeurIPS / ICLR / ICML (main or reasoning/RL workshops), COLM, TMLR
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Possible Issues":
            """
            1. GPU Time for RL:
            - ISSUE: GRPO needs many rollouts per step
            - SOLUTION: 0.5-1.7B models, LoRA, vLLM rollouts, group size 8, short max length (1-2k tokens);
              each run is budgeted at roughly 10-20 GPU-hours and the run list is frozen in Week 3

            2. Cost of pass@256 Evaluation:
            - ISSUE: 256 samples x hundreds of problems x many checkpoints
            - SOLUTION: k=256 only on every 4th checkpoint and the final model; vLLM batching; cap
              generation length; reuse samples for all metrics

            3. Small Models May Not Improve at All:
            - ISSUE: Llama/OLMo 1B models may barely respond to RLVR on hard math
            - SOLUTION: Use GSM8K and easy Reasoning Gym levels where gains are known to appear; a flat
              result on one family is itself evidence for H2

            4. Noisy CoT Validity Judge:
            - SOLUTION: Calibrate against human labels in Week 3 and report all results both with and
              without the judge

            5. Training Instability:
            - SOLUTION: Follow published hyperparameters (Dr. GRPO, DAPO), monitor entropy and reward,
              restart from checkpoints

            6. Library Drift: pin TRL / vLLM versions from Week 1
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Additional Resources":
            """
            PRIMARY LIBRARIES:
            - TRL (GRPOTrainer): https://github.com/huggingface/trl
            - verl: https://github.com/volcengine/verl ; Unsloth: https://github.com/unslothai/unsloth
            - vLLM: https://github.com/vllm-project/vllm
            - math-verify: https://github.com/huggingface/Math-Verify
            - Reasoning Gym: https://github.com/open-thought/reasoning-gym

            KEY REFERENCE PAPERS:
            1. Shao, Z. et al. (2024). "DeepSeekMath." arXiv:2402.03300. (GRPO)
            2. DeepSeek-AI (2025). "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via
               Reinforcement Learning." arXiv:2501.12948.
            3. Yue, Y. et al. (2025). "Does Reinforcement Learning Really Incentivize Reasoning Capacity in
               LLMs Beyond the Base Model?" arXiv:2504.13837.
            4. Liu, M. et al. (2025). "ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries
               in Large Language Models." arXiv:2505.24864.
            5. Wen, X. et al. (2026). "Reinforcement Learning with Verifiable Rewards Implicitly
               Incentivizes Correct Reasoning in Base LLMs." ICLR. arXiv:2506.14245.
            6. Shao, R. et al. (2025). "Spurious Rewards: Rethinking Training Signals in RLVR."
               arXiv:2506.10947.
            7. Yu, Q. et al. (2025). "DAPO: An Open-Source LLM Reinforcement Learning System at Scale."
               arXiv:2503.14476.
            8. Liu, Z. et al. (2025). "Understanding R1-Zero-Like Training: A Critical Perspective."
               arXiv:2503.20783. (Dr. GRPO)
            9. Cui, G. et al. (2025). "The Entropy Mechanism of Reinforcement Learning for Reasoning
               Language Models." arXiv:2505.22617.
            10. Chen, Z. et al. (2025). "Pass@k Training for Adaptively Balancing Exploration and
                Exploitation of Large Reasoning Models." arXiv:2508.10751.
            11. Stojanovski, Z. et al. (2025). "Reasoning Gym: Reasoning Environments for Reinforcement
                Learning with Verifiable Rewards." arXiv:2505.24760.
            12. Chen, M. et al. (2021). "Evaluating Large Language Models Trained on Code." (unbiased pass@k)
            13. Lightman, H. et al. (2023). "Let's Verify Step by Step." (MATH-500)

            REQUIRED LIBRARIES: torch, transformers, trl, peft, vllm, math-verify, reasoning-gym, datasets,
            pandas, scipy, statsmodels, matplotlib, plotly (Sankey), wandb

            COMPUTE: AWS g5.2xlarge (1x A10G, 24 GB): 0.5-1.7B policies with LoRA or full FT in bf16, vLLM
            colocated for rollouts.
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
