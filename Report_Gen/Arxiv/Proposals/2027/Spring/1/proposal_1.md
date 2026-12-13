
# Capstone Proposal
## CascadeBench: How Do Errors Propagate Through Multi-Agent LLM Systems? Controlled Fault Injection, Topology-Dependent Amplification, and Learned Failure Attribution with Small Open-Weight Agents
### Proposed by: Dr. Amir Jafari
#### Email: ajafari@gwu.edu
#### Advisor: Amir Jafari
#### The George Washington University, Washington DC  
#### Data Science Program


## 1 Objective:  

            When a multi-agent LLM system (MAS) fails, two questions matter: did one agent's local
            mistake cause the failure, and would the system have absorbed that mistake under a different
            communication topology? Failure attribution -- identifying *which agent* made the decisive
            error and *at which step* -- has become an active research area since the Who&When benchmark
            (Zhang et al., ICML 2025) and the MAST failure taxonomy (Cemri et al., 2025), but progress is
            limited by data: human-annotated failure logs are expensive (Who&When has fewer than 200), and
            the ground-truth root cause of a natural failure is often ambiguous. At the same time, the
            literature disagrees on whether errors *amplify* or *attenuate* as they travel through agent
            pipelines, and whether topology (chain, star, mesh, debate) matters at all.

            This project resolves both problems with one idea: controlled fault injection. Instead of
            waiting for agents to fail and then annotating why, the team injects a known error of a known
            type at a known agent and step into an otherwise healthy run, then observes whether the system
            recovers, absorbs, or amplifies it. Because the fault is planted, the ground-truth attribution
            label is free, which makes it possible to build a large, cleanly labeled attribution dataset and
            to measure propagation causally (faulty run vs. identical clean run) rather than
            correlationally. Everything runs on small (3-8B) open-weight agents on a single AWS g5.2xlarge
            instance (1x NVIDIA A10G, 24 GB VRAM).

            Key Objectives:
            1. Build four MAS topologies over a shared agent library: (A) sequential chain
               (planner -> solver -> reviewer -> finalizer), (B) star / orchestrator-worker
               (Magentic-One style), (C) fully connected multi-agent debate, and (D) a hierarchical
               team with a verifier agent, all served from local 4-bit backbones via vLLM.
            2. Define a fault-injection library of six error types -- arithmetic/logic error, factual
               error, fabricated citation/evidence, corrupted tool output, dropped constraint
               (instruction loss), and a role-violating "override" message -- injectable at any agent and
               any step.
            3. Run paired clean/faulty executions on three verifiable task families (math reasoning,
               multi-hop QA, code generation) and measure a Propagation Rate, an Amplification Factor, and
               a Recovery Rate for every (topology, fault type, injection position, backbone) cell.
            4. Use the injected runs as free supervision to train a small failure-attribution model
               (agent-level and step-level) and test whether it transfers to *natural*, human-labeled
               failures in Who&When -- a direct comparison against prompting-based LLM-judge attribution.
            5. Evaluate two cheap defenses (a dedicated verifier agent and message-level sanitization) as
               interventions on the propagation curves, and release everything as CascadeBench.
            

![Figure 1: Example figure](2027_Spring_1.png)
*Figure 1: Caption*

## 2 Dataset:  

            All datasets are public and have automatic verifiers, so "system failure" is measured without
            human labeling. The project organizes them into task data, attribution data, and generated
            data.

            TIER 1 -- VERIFIABLE TASKS THE MULTI-AGENT SYSTEMS SOLVE:
            1. GSM8K (Cobbe et al., 2021) and MATH-500 (Hendrycks et al., 2021; Lightman et al., 2023
               split) -- math reasoning with exact-match answer checking:
               https://huggingface.co/datasets/openai/gsm8k ,
               https://huggingface.co/datasets/HuggingFaceH4/MATH-500
            2. HotpotQA (Yang et al., 2018) distractor setting and 2WikiMultiHopQA (Ho et al., 2020) --
               multi-hop QA with supporting-fact annotations, used so a "factual error" fault can be
               checked against gold evidence: https://huggingface.co/datasets/hotpotqa/hotpot_qa
            3. HumanEval+ and MBPP+ from EvalPlus (Liu et al., 2023) -- code generation with extended unit
               tests, so a "corrupted tool output" fault can be injected into the code-execution tool:
               https://github.com/evalplus/evalplus

            TIER 2 -- HUMAN-LABELED FAILURE ATTRIBUTION (evaluation only, never trained on):
            4. Who&When (Zhang et al., 2025) -- failure logs from 127 multi-agent systems annotated with the
               responsible agent and decisive error step (hand-crafted and algorithm-generated subsets):
               https://huggingface.co/datasets/Kevin355/Who_and_When
            5. MAST / MAD dataset (Cemri et al., 2025) -- multi-agent traces annotated with a 14-mode
               failure taxonomy, used to check that the injected fault types cover realistic failure modes:
               https://github.com/multi-agent-systems-failure-taxonomy/MAST

            TIER 3 -- GENERATED BY THE PROJECT (released as part of CascadeBench):
            6. CascadeTraces: ~20-40k paired clean/faulty execution traces, each with the injected fault's
               type, agent, step, and the outcome (recovered / absorbed / propagated / amplified). This is
               the training set for the attribution model and the main released artifact.

            DATA PREPARATION:
            - A common trace schema (JSONL: run_id, topology, agent, step, message, tool calls, fault
              metadata, verifier outcome) shared by all topologies and by the Who&When loader
            - Fixed task subsets (e.g., 500 problems per task family) and fixed seeds so every faulty run
              has a clean twin with identical sampling settings
            - No external web APIs: all tools (Python executor, Wikipedia-passage retriever over the
              HotpotQA context) run locally for reproducibility
            

## 3 Rationale:  

            Multi-agent systems are now a default design pattern for LLM applications (AutoGen,
            LangGraph, CrewAI, Magentic-One, MetaGPT), and the research community has shifted from "can
            agents collaborate?" to "why do they fail, and who is to blame?". Cemri et al. (2025) showed
            that many failures in popular MAS frameworks come from inter-agent misalignment and weak
            verification rather than from any single model's capability. Zhang et al. (2025) then showed
            that even strong LLMs are poor at automated failure attribution: step-level accuracy on
            Who&When is low, and a flurry of 2026 follow-ups (error-propagation modeling, influence-graph
            attribution, counterfactual re-execution) still trains and evaluates on very small labeled sets.

            Meanwhile, the security-oriented literature on prompt infection (Lee & Tiwari, 2024) and
            topology-guided defenses (G-Safeguard, Wang et al., 2025) studied propagation only for
            adversarial injections, and reports conflicting conclusions -- some studies find topology barely
            matters, others find errors attenuate down delegation chains. Ordinary, non-adversarial errors
            (a wrong intermediate number, a dropped constraint) have barely been studied causally.

            WHY THIS PROJECT IS TIMELY AND PUBLISHABLE:
            - Fault injection turns attribution into a supervised problem with unlimited, perfectly labeled
              data -- a clean methodological contribution that directly addresses the field's data
              bottleneck.
            - Paired clean/faulty runs give *causal* propagation estimates, so the project can settle the
              amplification-vs-attenuation disagreement for each topology with confidence intervals.
            - The sim-to-real question (H3: does an attributor trained on injected faults work on natural
              failures?) is a sharp, falsifiable test; either answer is publishable.
            - Everything uses small open-weight agents on one GPU, which is also the regime where most
              practitioners deploy MAS and where errors are most frequent.
            - Target venues: NeurIPS/ICLR/ICML LLM-agent and MAS workshops, ACL/EMNLP (Findings), AAMAS, and
              the NeurIPS Datasets & Benchmarks track for CascadeTraces.
            

## 4 Approach:  

            PHASE 1: INFRASTRUCTURE & TOPOLOGIES (Weeks 1-3)

            [Week 1: Setup & Serving]
            - Install vLLM, LangGraph (or AutoGen), EvalPlus, and the trace-logging layer; repository
              structure: agents/, topologies/, faults/, tasks/, attribution/, analysis/
            - Serve Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, and a small agent (Qwen2.5-3B-Instruct or
              Llama-3.2-3B-Instruct), 4-bit AWQ, behind one local OpenAI-compatible endpoint
            - Build the three task loaders with automatic verifiers; fix evaluation subsets and seeds

            [Week 2: Four Topologies]
            - Implement (A) chain, (B) star/orchestrator-worker, (C) 3-agent debate with judge, (D)
              hierarchical team with verifier, all sharing one role/prompt library and one trace schema
            - Every run is deterministic given (seed, topology, backbone), so clean twins can be replayed

            [Week 3: Clean Baselines]
            - Run all topologies x backbones x tasks without faults; record accuracy, token cost, and the
              natural failure rate. Natural failures are kept as a separate "in-the-wild" test set.


            PHASE 2: FAULT INJECTION LIBRARY (Weeks 4-5)

            [Week 4: Fault Types]
            - Implement six fault injectors as message-rewriting hooks: (F1) arithmetic/logic error, (F2)
              factual error (swap an entity with a plausible distractor from HotpotQA context), (F3)
              fabricated evidence/citation, (F4) corrupted tool output (wrong execution result), (F5)
              dropped constraint, (F6) role-violating override message
            - Each injector is validated: an LLM check plus manual review of ~50 samples per type confirms
              the injected message is actually wrong and still fluent (not trivially detectable)

            [Week 5: Injection Positions]
            - Injection position is a controlled variable: which agent (hub vs. leaf, early vs. late role)
              and which step (first third, middle, last third of the run)
            - Pilot sweep on GSM8K to size the full run matrix inside the GPU budget


            PHASE 3: PROPAGATION SWEEP (Weeks 6-8)

            [Weeks 6-7: Full Sweep]
            - Paired clean/faulty runs for every (topology x fault type x position x backbone x task) cell
            - Metrics per cell:
              Propagation Rate  = P(system fails | fault injected, clean twin succeeded)
              Amplification Factor = number of downstream messages that repeat or build on the error
              Recovery Rate = P(error explicitly corrected by a later agent)
              Time-to-Recovery = steps between injection and correction

            [Week 8: Defenses]
            - Add two interventions: a dedicated verifier agent and a message sanitization step (a small
              model rewrites each inter-agent message to strip unsupported claims); re-run the sweep on a
              stratified subset and measure how much each defense lowers the Propagation Rate per token
              of extra cost


            PHASE 4: LEARNED FAILURE ATTRIBUTION (Weeks 9-11)

            [Week 9: CascadeTraces Dataset]
            - Assemble the injected traces that ended in failure into CascadeTraces with gold
              (agent, step) labels; split by topology and task so generalization can be tested

            [Week 10: Attribution Models]
            - Baselines: prompting-based attribution from Who&When (all-at-once, step-by-step, binary
              search) using the local 7-8B models
            - Trained attributor: QLoRA fine-tune of Qwen2.5-3B/7B to output (agent, step) given a trace;
              plus a lightweight counterfactual-replay attributor that re-runs from candidate steps

            [Week 11: Sim-to-Real Transfer]
            - Evaluate all attributors on held-out topologies, on the project's natural failures, and on
              Who&When (never seen in training); report agent-level and step-level accuracy


            PHASE 5: ANALYSIS & HYPOTHESIS TESTING (Weeks 12-13)

            [Week 12: Hypothesis Tests]
              H1: Topology determines whether errors amplify or attenuate -- debate and verifier-equipped
                  hierarchies recover from injected errors significantly more often than chains at matched
                  token budget.
              H2: Injection position predicts failure more than fault type: errors injected at hub agents
                  (orchestrator/planner) and early steps propagate more than errors at leaves or late steps.
              H3: An attributor fine-tuned only on injected faults beats prompting-based LLM-judge
                  attribution on natural Who&When failures at step level.
              H4: Small backbones are more susceptible to "confident" faults (fabricated evidence,
                  override messages) than to arithmetic faults, and backbone size changes the ranking.

            [Week 13: Statistics]
            - Mixed-effects logistic regression of failure on topology, fault type, position, and backbone
              (task and problem as random effects); bootstrap CIs on all rates; ablations


            PHASE 6: PAPER & RELEASE (Weeks 14-15)

            [Week 14: Paper Draft]
            Paper (8-9 pages, ACL/EMNLP or NeurIPS workshop format):
            1. Abstract and Introduction: the data bottleneck in MAS failure attribution
            2. Related Work: MAST, Who&When, prompt infection, G-Safeguard, error-propagation attribution
            3. CascadeBench: topologies, fault library, paired-run protocol
            4. Propagation Results (H1, H2, H4) and Defenses
            5. Learned Attribution and Sim-to-Real Transfer (H3)
            6. Guidelines for designing failure-tolerant MAS

            [Week 15: Release]
            - Public repo: run_cascade.py --topology all --fault all --backbone all; CascadeTraces on
              HuggingFace; trained attributor weights; notebooks per phase; final presentation
            

## 5 Timeline:  

            Week 1:    Setup, vLLM serving of 3 backbones, task loaders and verifiers
            Week 2:    Four MAS topologies (chain, star, debate, hierarchical+verifier) with shared trace schema
            Week 3:    Clean baselines across topologies/backbones/tasks; natural-failure test set
            Week 4:    Six fault injectors implemented and validated
            Week 5:    Injection-position controls; pilot sweep; final run matrix sized to GPU budget
            Week 6:    Full paired propagation sweep (part 1)
            Week 7:    Full paired propagation sweep (part 2); propagation/recovery metrics
            Week 8:    Defenses (verifier agent, message sanitization) evaluated
            Week 9:    CascadeTraces dataset assembled with gold (agent, step) labels
            Week 10:   Prompting-based and fine-tuned (QLoRA) attribution models
            Week 11:   Sim-to-real transfer test on natural failures and Who&When
            Week 12:   Hypothesis tests H1-H4
            Week 13:   Mixed-effects statistics, ablations, figures
            Week 14:   Research paper draft
            Week 15:   Code + dataset release, final presentation

            TOTAL: 15 weeks (one semester)

            KEY MILESTONES:
            - Week 3:  All four topologies running end to end with clean baselines
            - Week 5:  Fault library validated; run matrix frozen
            - Week 8:  Propagation sweep and defense evaluation complete
            - Week 11: Attribution models trained and transfer-tested on Who&When
            - Week 13: H1-H4 resolved with statistics
            - Week 15: Paper submitted; CascadeBench released

            DELIVERABLES:
            - CascadeBench framework (topologies + fault-injection library + paired-run protocol)
            - CascadeTraces dataset with perfect attribution labels
            - A fine-tuned small failure-attribution model and its Who&When transfer results
            - Propagation/recovery maps per topology and a design-guideline table
            - Research paper draft and reproducible notebooks
            


## 6 Expected Number Students:  

            RECOMMENDED: 2-3 students

            ROLE DISTRIBUTION FOR 2 STUDENTS:

            Student 1: Multi-Agent Systems & Fault Injection
            - Responsibilities: vLLM serving, four topologies, trace schema, fault-injection library and
              its validation, propagation sweep, defenses
            - Skills: Python, LangGraph/AutoGen, prompt engineering, LLM serving

            Student 2: Attribution Modeling & Analysis
            - Responsibilities: CascadeTraces assembly, prompting baselines, QLoRA attributor training,
              Who&When transfer evaluation, mixed-effects statistics
            - Skills: PyTorch, HuggingFace PEFT/TRL, statistics

            SHARED: hypothesis testing, figures, paper writing, release, presentation

            FOR 3 STUDENTS (optional):
            Student 3: Evaluation Infrastructure & Defenses -- run orchestration and caching, verifier
            and sanitization defenses, the in-the-wild natural-failure study, visualization dashboard
            

## 7 Possible Issues:  

            1. Injected Faults May Be Unrealistic:
            - ISSUE: Planted errors could be easier (or harder) to catch than natural ones
            - SOLUTION: Validate fluency/plausibility per fault type; compare the fault distribution to MAST
              failure modes; the sim-to-real test on Who&When (H3) measures this gap directly

            2. Compute Budget for Paired Runs:
            - ISSUE: Every faulty run needs a clean twin; MAS runs cost several times a single call
            - SOLUTION: Cache clean runs and replay up to the injection step (only the suffix is
              regenerated); 4-bit models, vLLM prefix caching, a run matrix frozen in Week 5

            3. Non-Determinism:
            - ISSUE: Sampling noise could be mistaken for propagation effects
            - SOLUTION: Fixed seeds, greedy or low-temperature decoding, and a "null injection" control
              (an innocuous rewrite) to estimate the noise floor

            4. Who&When Uses Different Frameworks and Stronger Models:
            - ISSUE: Distribution shift between CascadeTraces and Who&When logs
            - SOLUTION: Normalize both into one trace schema; report transfer honestly -- a failure to
              transfer is itself a publishable finding about synthetic supervision

            5. Ceiling or Floor Effects:
            - ISSUE: Tasks too easy (always recover) or too hard (always fail)
            - SOLUTION: Pilot in Week 5 selects problem subsets where clean accuracy is 50-85%

            6. Library Drift: pin all versions in requirements.txt from Week 1
            


## Contact
- Author: Amir Jafari
- Email: [ajafari@gwu.edu](mailto:ajafari@gwu.edu)
- GitHub: [](https://github.com/)
