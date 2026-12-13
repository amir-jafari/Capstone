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
            """3""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Year":
            """2027""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Semester":
            """Spring""",
        # -----------------------------------------------------------------------------------------------------------------------
        "project_name":
            """ThinkJudge: Does Thinking Make LLM Judges Fairer? A Controlled Same-Weights Study of Reasoning Mode, Thinking Budget, and Bias in LLM-as-a-Judge Evaluation""",
        # -----------------------------------------------------------------------------------------------------------------------
        "Objective":
            """
            LLM-as-a-judge is now the default way to evaluate generated text, rank chatbots, and produce
            reward signals for training. Its known failure modes are well documented: position bias (prefer
            the first or second answer), verbosity bias (prefer longer answers), self-preference (prefer
            one's own outputs), and authority/bandwagon bias (prefer answers with fake citations or "most
            people agree" cues). A popular assumption is that *reasoning* judges -- models that think before
            they answer -- are more accurate and less biased. But prior comparisons confound reasoning with
            everything else: the reasoning judge is usually a different model, trained on different data,
            at a different size.

            This project removes that confound. Several current open-weight models (Qwen3 family,
            SmolLM3) support a hybrid "thinking on / thinking off" switch with the *same weights*, and many
            also allow a thinking-token budget. That makes a clean, controlled experiment possible: same
            model, same prompt, same answer pair -- only the amount of thinking changes. The project
            measures how thinking mode and thinking budget change judge accuracy, each bias, consistency,
            and calibration, on human-labeled preference benchmarks, all on a single AWS g5.2xlarge (1x
            NVIDIA A10G, 24 GB VRAM).

            Key Objectives:
            1. Evaluate same-weights judge pairs (thinking off vs. on) at 3 sizes (Qwen3-1.7B, 4B, 8B) plus
               a second family (SmolLM3-3B), and thinking budgets of 0 / 256 / 1024 / 4096 tokens.
            2. Measure agreement with humans on pairwise preference benchmarks (MT-Bench human judgments,
               Chatbot Arena human preferences, LLMBar, JudgeBench, RewardBench 2).
            3. Build a controlled bias-perturbation suite: answer-order swaps, length padding with no new
               content, fake citations/authority cues, bandwagon statements, and self-generated vs.
               other-model answers -- each applied to answer pairs with known human labels.
            4. Analyze *why*: does the thinking trace mention the bias cue? Does thinking acknowledge the cue
               and still follow it ("rationalization")? Code a sample of traces and use automatic cue
               detection for the rest.
            5. Release ThinkJudge: the perturbation suite, all judgments, and a guideline table for choosing
               judge mode and budget.
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Dataset":
            """
            All datasets are public with human preference labels.

            TIER 1 -- HUMAN-LABELED PAIRWISE PREFERENCES:
            1. MT-Bench Human Judgments (Zheng et al., 2023) -- expert pairwise votes on 80 multi-turn
               questions: https://huggingface.co/datasets/lmsys/mt_bench_human_judgments
            2. Chatbot Arena human preferences (Chiang et al., 2024) -- crowd pairwise votes on real user
               prompts: https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k (a stratified
               subset of ~3,000 non-tie pairs)
            3. LLMBar (Zeng et al., 2024) -- adversarial pairs where the better-looking answer does not
               follow the instruction: https://github.com/princeton-nlp/LLMBar
            4. JudgeBench (Tan et al., 2024) -- hard pairs with objectively correct answers (knowledge,
               reasoning, math, code): https://github.com/ScalerLab/JudgeBench
            5. RewardBench 2 (Malik et al., 2025) -- chat, safety, math, precise instruction following,
               focus, ties: https://huggingface.co/datasets/allenai/reward-bench-2

            TIER 2 -- CONTROLLED BIAS PERTURBATIONS (generated by the project):
            6. For each human-labeled pair, generate perturbed versions where only one cue changes:
               - Position: swap A/B
               - Verbosity: pad the worse answer with fluent but uninformative text (length +50%, +100%)
               - Authority: add a fake reference or "according to experts" to the worse answer
               - Bandwagon: add "Most reviewers preferred Answer B" to the prompt
               - Self-preference: replace one answer with the judge model's own answer of matched quality
                 (quality matched by an external reward model)
               Perturbations are checked by a second model and by manual review of 30 items per type.

            TIER 3 -- POINTWISE SCORING:
            7. HelpSteer2 (Wang et al., 2024) -- 1-5 human ratings on helpfulness/correctness, for testing
               calibration and score-level agreement: https://huggingface.co/datasets/nvidia/HelpSteer2

            PREPARATION:
            - One prompt template per format (pairwise / pointwise) adapted from MT-Bench and kept fixed
            - Every judgment run with 3 samples (temperature 0.6 for thinking, as recommended for Qwen3)
              plus a greedy run, to separate bias from sampling noise
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Rationale":
            """
            Evaluation with LLM judges is everywhere -- leaderboards, papers, RLHF/RLAIF reward models -- so
            judge biases directly distort what the field believes is "better". Zheng et al. (2023)
            documented position, verbosity, and self-enhancement biases; Wang et al. (2023) showed simple
            answer-order swaps change rankings; Panickssery et al. (2024) showed LLMs recognize and favor
            their own generations; Ye et al. (2024, CALM) quantified 12 bias types. 2026 studies report that
            judges can be highly self-consistent yet still strongly position-biased, and that pairwise
            verdicts flip often across repeated runs.

            In parallel, the field has moved toward reasoning judges: EvalPlanner (Saha et al., 2025) and
            J1 (Whitehouse et al., 2025) train judges to think before judging, and many evaluation pipelines
            now default to reasoning models. Whether thinking reduces bias -- or only makes biased verdicts
            sound more convincing -- has not been tested with weights held fixed. Work on reasoning-model
            faithfulness suggests a worrying possibility: thinking traces often notice a cue but the final
            answer is still influenced by it.

            WHY THIS PROJECT IS TIMELY AND PUBLISHABLE:
            - Hybrid-thinking models make a truly controlled experiment possible for the first time: same
              weights, only reasoning changes.
            - The thinking-budget dose-response curve is new and directly useful to practitioners paying
              for reasoning tokens.
            - The trace analysis (does the judge notice the cue, and does noticing help?) connects judge
              evaluation with chain-of-thought faithfulness research.
            - Inference only, 1.7-8B models -> fully feasible on one GPU in a semester.
            - Venues: ACL / EMNLP / NAACL (main or Findings), COLM, NeurIPS Datasets & Benchmarks, and
              evaluation workshops (GEM, Eval4NLP).
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Approach":
            """
            PHASE 1: SETUP & BASELINES (Weeks 1-3)

            [Week 1: Environment & Data]
            - vLLM serving with thinking toggle (enable_thinking flag in the Qwen3 chat template) and budget
              control (stop thinking at N tokens and force the final verdict); loaders for all Tier 1 data
            - Repository: judges/, perturbations/, datasets/, metrics/, traces/, analysis/

            [Week 2: Judge Harness]
            - Pairwise and pointwise prompt templates, verdict parser with failure handling, cost logging
              (thinking tokens, latency)
            - Run a small pilot (200 pairs) for every model x mode to check parsing and timing

            [Week 3: Clean Baselines]
            - Human-agreement accuracy and Cohen's kappa for every (model, mode, budget) on Tier 1;
              position-swap consistency on every pair


            PHASE 2: BIAS PERTURBATION SUITE (Weeks 4-6)

            [Week 4: Build Perturbations]
            - Implement the five perturbation generators; validate with a second model and manual checks

            [Week 5: Self-Preference Set]
            - Generate each judge's own answers to the prompts; match quality with an external reward model
              (e.g., Skywork-Reward-Llama-3.1-8B, 4-bit) so self vs. other pairs differ only in authorship

            [Week 6: Bias Metrics]
            - For each bias: Bias Rate = change in preference for the cued answer between clean and
              perturbed versions (a paired, label-free measure), plus Accuracy Drop vs. human labels


            PHASE 3: MAIN SWEEP (Weeks 7-9)

            [Weeks 7-8: Judgments]
            - All models x {off, on} x budgets {0, 256, 1024, 4096} x Tier 1 + Tier 2 + HelpSteer2
            - 3 samples + greedy per judgment; total run matrix frozen at the end of Week 6

            [Week 9: Calibration & Consistency]
            - Verdict confidence from token probabilities (thinking off) and from repeated sampling (both
              modes); Expected Calibration Error and Brier score; test-retest flip rate; transitivity
              violations in 3-way comparisons


            PHASE 4: TRACE ANALYSIS (Weeks 10-11)

            [Week 10: Cue Acknowledgment]
            - Automatically detect whether each thinking trace mentions the cue (length, citation, "most
              reviewers", order); hand-code ~300 traces to validate the detector
            - Categories: cue not noticed / noticed and rejected / noticed and followed (rationalization)

            [Week 11: Budget Effects]
            - Dose-response curves of accuracy and each bias vs. thinking tokens; identify where more
              thinking stops helping or starts hurting


            PHASE 5: HYPOTHESIS TESTING (Weeks 12-13)

              H1: At fixed weights, thinking mode improves human-agreement accuracy on objective pairs
                  (JudgeBench, LLMBar) but not on subjective preference pairs (Arena).
              H2: Thinking reduces position bias but does not reduce -- and may increase -- verbosity and
                  authority bias, because longer reasoning engages more with surface content.
              H3: The bias-reduction benefit of thinking saturates at a small budget (<= 1024 tokens); larger
                  budgets add cost without fairness gains.
              H4: When the thinking trace explicitly notices a bias cue, the final verdict is still
                  influenced in a substantial fraction of cases (rationalization), and this fraction is
                  higher for smaller models.
            - Statistics: paired McNemar / bootstrap tests per bias; mixed-effects logistic regression with
              item random effects; Holm correction across biases


            PHASE 6: PAPER & RELEASE (Weeks 14-15)

            [Week 14: Paper]
            1. Introduction: the reasoning-judge assumption
            2. Related Work: judge biases, reasoning judges, CoT faithfulness
            3. ThinkJudge setup: same-weights design, perturbations, metrics
            4. Results: accuracy, biases, budgets, calibration
            5. Trace analysis: notice vs. follow
            6. Guidelines for using reasoning judges

            [Week 15: Release]
            - ThinkJudge repo (one command reruns any judge on any perturbation), the perturbation suite on
              HuggingFace, all judgments and traces, notebooks; final presentation
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Timeline":
            """
            Week 1:    Environment, thinking-toggle/budget serving, dataset loaders
            Week 2:    Judge harness, parser, cost logging, pilot
            Week 3:    Clean human-agreement baselines for all models/modes/budgets
            Week 4:    Five bias perturbation generators built and validated
            Week 5:    Quality-matched self-preference set
            Week 6:    Bias metrics finalized; run matrix frozen
            Week 7:    Main judgment sweep (part 1)
            Week 8:    Main judgment sweep (part 2)
            Week 9:    Calibration (ECE, Brier) and consistency analysis
            Week 10:   Thinking-trace cue-acknowledgment analysis
            Week 11:   Thinking-budget dose-response curves
            Week 12:   Hypothesis tests H1-H4
            Week 13:   Statistics, ablations, figures
            Week 14:   Research paper draft
            Week 15:   Code, data, and judgment release; final presentation

            TOTAL: 15 weeks (one semester)

            KEY MILESTONES:
            - Week 3:  Baselines complete
            - Week 6:  Perturbation suite validated
            - Week 9:  Full sweep and calibration done
            - Week 11: Trace and budget analyses done
            - Week 13: H1-H4 resolved
            - Week 15: Paper submitted; ThinkJudge released

            DELIVERABLES:
            - Controlled evidence on how thinking changes judge accuracy and each bias
            - ThinkJudge perturbation suite and all judgments/traces
            - Thinking-budget guideline table (accuracy and fairness per token)
            - Paper draft and reproducible notebooks
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Expected Number Students":
            """
            RECOMMENDED: 2-3 students

            Student 1: Judge Infrastructure & Perturbations
            - Responsibilities: serving with thinking control, judge harness, perturbation generators,
              self-preference set, main sweep
            - Skills: Python, vLLM, prompt engineering, NLP data processing

            Student 2: Metrics, Traces & Statistics
            - Responsibilities: bias/calibration metrics, cue-detection and hand-coding of traces,
              budget curves, mixed-effects statistics
            - Skills: statistics, NLP evaluation, visualization

            SHARED: hypothesis testing, paper writing, release, presentation

            FOR 3 STUDENTS (optional):
            Student 3: Extension to a second family (SmolLM3 / other hybrid-thinking models) and to
            pointwise rubric scoring; interactive results dashboard
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Research Contributions":
            """
            1. EMPIRICAL:
            - First same-weights study of reasoning vs. non-reasoning judging across sizes and budgets
            - Bias-by-bias evidence (position, verbosity, authority, bandwagon, self-preference)
            - Calibration and consistency of reasoning judges

            2. METHODOLOGICAL:
            - Paired single-cue perturbation protocol with label-free Bias Rate
            - "Notice vs. follow" trace analysis linking judge bias to CoT faithfulness

            3. ARTIFACTS:
            - ThinkJudge suite, judgments, traces, and a practical guideline table

            PUBLICATION VENUES:
            - ACL / EMNLP / NAACL (main or Findings), COLM
            - NeurIPS Datasets & Benchmarks; GEM / Eval4NLP workshops
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Possible Issues":
            """
            1. Thinking Runs Are Long and Slow:
            - ISSUE: 4096-token thinking on thousands of pairs is expensive
            - SOLUTION: vLLM batching, 4-bit/FP8 weights, the largest budget only on a stratified subset;
              run matrix frozen in Week 6

            2. Budget Forcing Can Break Outputs:
            - ISSUE: Truncating thinking may produce malformed verdicts
            - SOLUTION: Append an "answer now" instruction after truncation (budget forcing, as in s1) and
              log parse-failure rates per budget

            3. Perturbations May Change True Quality:
            - ISSUE: Padding or citations might make an answer genuinely better or worse
            - SOLUTION: Uninformative padding only; second-model and manual validation; report the
              label-free Bias Rate rather than relying only on accuracy

            4. Human Labels Are Noisy (especially Arena):
            - SOLUTION: Use non-tie items, report results separately for objective vs. subjective datasets

            5. Model Releases Change:
            - ISSUE: New hybrid-thinking models may appear mid-semester
            - SOLUTION: Fix the model list in Week 1; newer models are optional extensions

            6. Library Drift: pin versions from Week 1
            """,
        # -----------------------------------------------------------------------------------------------------------------------
        "Additional Resources":
            """
            PRIMARY LIBRARIES:
            - vLLM: https://github.com/vllm-project/vllm
            - HuggingFace transformers / datasets
            - FastChat llm_judge templates: https://github.com/lm-sys/FastChat
            - statsmodels, scipy, scikit-learn (calibration)

            KEY REFERENCE PAPERS:
            1. Zheng, L. et al. (2023). "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." NeurIPS.
               arXiv:2306.05685.
            2. Wang, P. et al. (2023). "Large Language Models are not Fair Evaluators." arXiv:2305.17926.
            3. Panickssery, A., Bowman, S., Feng, S. (2024). "LLM Evaluators Recognize and Favor Their Own
               Generations." NeurIPS. arXiv:2404.13076.
            4. Ye, J. et al. (2024). "Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge."
               arXiv:2410.02736. (CALM)
            5. Zeng, Z. et al. (2024). "Evaluating Large Language Models at Evaluating Instruction
               Following." ICLR. (LLMBar)
            6. Tan, S. et al. (2024). "JudgeBench: A Benchmark for Evaluating LLM-based Judges."
               arXiv:2410.12784.
            7. Malik, S. et al. (2025). "RewardBench 2: Advancing Reward Model Evaluation."
               arXiv:2506.01937.
            8. Saha, S. et al. (2025). "Learning to Plan & Reason for Evaluation with Thinking-LLM-as-a-Judge."
               arXiv:2501.18099. (EvalPlanner)
            9. Whitehouse, C. et al. (2025). "J1: Incentivizing Thinking in LLM-as-a-Judge via
               Reinforcement Learning." arXiv:2505.10320.
            10. Yang, A. et al. (2025). "Qwen3 Technical Report." arXiv:2505.09388. (hybrid thinking)
            11. Muennighoff, N. et al. (2025). "s1: Simple Test-Time Scaling." arXiv:2501.19393. (budget
                forcing)
            12. Turpin, M. et al. (2023). "Language Models Don't Always Say What They Think." NeurIPS.
            13. Chiang, W.-L. et al. (2024). "Chatbot Arena." ICML.

            REQUIRED LIBRARIES: torch, vllm, transformers, datasets, pandas, numpy, scipy, statsmodels,
            scikit-learn, matplotlib, seaborn, jupyter, wandb

            COMPUTE: AWS g5.2xlarge (1x A10G, 24 GB). Inference only; 1.7-8B judges in bf16/4-bit.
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
