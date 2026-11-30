#!/usr/bin/env python3
"""Generate fixed paper artefacts and a separate corrected LaTeX manuscript."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from td_mopso_revised.core import get_scenarios
from td_mopso_revised.reporting import generate_all

def write_extra_tables(results: Path, output: Path) -> None:
    tables=output/'tables'
    selection=pd.read_csv(results/'downstream_selection_manifest.csv')
    summary=selection.groupby('method').agg(selected_designs=('selected_hash','size'),feasible_at_095=('threshold_feasible','mean'),median_efficiency=('selected_efficiency','median')).reset_index()
    summary.method=summary.method.map({'td_mopso_d':'TD-MOPSO-D','td_mopso_d_ls':'TD-MOPSO-D-LS'})
    summary.to_csv(tables/'fixed_selection_summary.csv',index=False)
    (tables/'fixed_selection_summary.tex').write_text(summary.to_latex(index=False,float_format='%.3f',caption='Deterministic downstream archive selection. Each selected member comes from a B--PROB archive evaluated with 16 common Sobol draws; the 0.95 external reference is retrospective.',label='tab:fixed_selection_summary',column_format='lrrr',escape=True))
    settings=pd.DataFrame([
        ('TD-MOPSO-P/D/HV','24','40 iterations; 984 evaluations','60','Inherited implementation; prespecified'),
        ('TD-MOPSO-D-LS','24 swarm + 6 local proposals','32 cycles; 984 evaluations','60','Limited parameter screen on overlapping scenarios'),
        ('NSGA-II','24','40 iterations; 984 evaluations','60','Prespecified lightweight categorical comparator'),
        ('MOEA/D','24','40 iterations; 984 evaluations','60','Prespecified lightweight categorical comparator'),
        ('VS-RLS','one archive parent','984 evaluations','60','Prespecified lightweight randomized-local-search comparator'),
        ('Coordinate exchange','one incumbent','up to 984 evaluations','n/a','Traditional external reference'),
        ('Simulated annealing','one incumbent','984 evaluations','n/a','Traditional external reference'),
        ('Single-objective GA','24','40 iterations; 984 evaluations','n/a','Traditional external reference'),
    ],columns=['Method','Population or allocation','Stopping rule','Archive','Setting provenance'])
    settings.to_csv(tables/'fixed_comparator_configuration.csv',index=False)
    (tables/'fixed_comparator_configuration.tex').write_text(settings.to_latex(
        index=False,longtable=True,escape=True,
        caption='Comparator budgets and setting provenance. An objective evaluation includes initialization and every evaluated proposal; duplicate cached designs are still proposals but do not trigger a second objective calculation.',
        label='tab:fixed_config',column_format='p{3.0cm}p{3.0cm}p{3.3cm}p{1.1cm}p{6.0cm}'))
    operators=pd.DataFrame([
        ('TD-MOPSO-P','Personal/archive/current coordinate copying 0.40/0.40/0.20; crowding leader','Mutation 0.20 to 0.03; tournament 2; epsilon 0; deterministic repair'),
        ('TD-MOPSO-D','As TD-MOPSO-P, with Tchebycheff leader and personal-best tie rule','Mutation 0.20 to 0.03; 24 fixed two-objective weights; tournament 2; epsilon 0; deterministic repair'),
        ('TD-MOPSO-HV','As TD-MOPSO-P, with hypervolume-contribution leader and tie rule','Mutation 0.20 to 0.03; tournament 2; epsilon 0; deterministic repair'),
        ('TD-MOPSO-D-LS','TD-MOPSO-D movement plus six uniformly archive-parented local proposals per cycle','Mutation 0.10 to 0.01; local perturbation decreases from $\\lceil\\sqrt{SJK}\\rceil$ to 1; deterministic repair'),
        ('NSGA-II','Binary tensor crossover (0.5 per coordinate); rank/crowding tournament selection','Mutation probability $1/(SJK)$ per coordinate; tournament 2; deterministic repair'),
        ('MOEA/D','Binary tensor crossover within eight nearest fixed-weight neighbours; Tchebycheff replacement','Mutation probability $1/(SJK)$ per coordinate; 24 fixed two-objective weights; deterministic repair'),
        ('VS-RLS','Uniform archive parent; perturb decreasing number of admissible coordinates','Step decreases from $\\lceil\\sqrt{SJK}\\rceil$ to 1; deterministic repair'),
        ('Coordinate exchange / SA / GA','Coordinate sweep / one-coordinate proposal / elite tensor crossover','Coordinate exchange stops at budget or local optimum; SA cools 0.05 to $10^{-5}$; GA retains top 6 and mutates one coordinate'),
    ],columns=['Method','Movement, selection, or replacement','Mutation, local search, and repair'])
    operators.to_csv(tables/'fixed_comparator_operators.csv',index=False)
    (tables/'fixed_comparator_operators.tex').write_text(operators.to_latex(
        index=False,longtable=True,escape=False,
        caption='Comparator operators. All settings are fixed before the reported main benchmark except the explicitly disclosed limited TD-MOPSO-D-LS mutation screen.',
        label='tab:fixed_operators',column_format='p{2.7cm}p{7.2cm}p{6.5cm}'))
    rows=[]
    for name,scenario in get_scenarios().items():
        rows.extend((name.replace('_',' '),attribute,'higher is preferred' if direction > 0 else 'lower is preferred') for attribute,direction in zip(scenario.attributes,scenario.directions))
    directions=pd.DataFrame(rows,columns=['Scenario','Attribute','Dominance direction'])
    directions.to_csv(tables/'fixed_dominance_directions.csv',index=False)
    (tables/'fixed_dominance_directions.tex').write_text(directions.to_latex(index=False,longtable=True,escape=True,caption='Attribute directions used in dominance screening. Dominance and realism remain diagnostics rather than hard feasibility restrictions.',label='tab:fixed_directions',column_format='lll'))
    realism=[]
    for scenario_name,scenario in get_scenarios().items():
        for rule in scenario.realism_rules:
            conditions='; '.join(
                f"{scenario.attributes[k]} in " + '/'.join(scenario.level_labels[k][level] for level in levels)
                for k,levels in rule.conditions.items())
            realism.append((scenario_name.replace('_',' '),rule.rule_id.replace('_',' '),scenario.modes[rule.mode],conditions,rule.weight,rule.rationale))
    realism=pd.DataFrame(realism,columns=['Scenario','Rule','Mode','Violation condition','Wt.','Rationale'])
    realism.to_csv(tables/'fixed_realism_rules.csv',index=False)
    (tables/'fixed_realism_rules.tex').write_text(realism.to_latex(
        index=False,longtable=True,escape=True,float_format='%.1f',
        caption='All researcher-specified realism diagnostics and weights. A penalty is the sum of violated rule weights divided by the number of rule--choice-set checks; it is neither a hard restriction nor an optimization objective in the main benchmark.',
        label='tab:fixed_realism',column_format='p{2.4cm}p{3.8cm}p{1.5cm}p{5.2cm}p{0.8cm}p{4.2cm}'))

def write_presentation_summary(results: Path, paper: Path) -> None:
    supplement=paper/'supplement'; supplement.mkdir(exist_ok=True)
    pairwise=pd.read_csv(results/'downstream_pairwise_n300.csv')
    pairwise.to_csv(supplement/'final_presentation_results.csv',index=False)
    text='''# Fixed paper-to-presentation results

Use only these fixed outputs in slides. Downstream tests use one scenario--design-seed cluster averaged over ten response replications.

## Required disclosures

- The revised post-abstract study expands 360 preliminary runs to 2,520 matched-budget runs and adds 63,000 downstream homogeneous-MNL fits.
- The heterogeneous condition is an integrated marginal mixed-probability misspecification stress test, not respondent-level panel mixed logit.
- TD-MOPSO-D-LS is a transport-specific swarm--local-search integration, not a new general-purpose optimization paradigm.
- Probability imbalance, dominance, realism, and respondent burden are distinct constructs.

## Source files

- `results/fixed/downstream_selection_manifest.csv`
- `results/fixed/downstream_pairwise_n300.csv`
- `paper/fixed_outputs/tables/`
- `paper/supplement/final_presentation_results.csv`
'''
    (supplement/'final_presentation_results.md').write_text(text)

def replace_table(text: str, label: str, replacement: str) -> str:
    label_at=text.index('\\label{'+label+'}')
    start=text.rfind('\\begin{table}[H]',0,label_at)
    end=text.index('\\end{table}',label_at)+len('\\end{table}')
    return text[:start]+replacement+text[end:]

def build_manuscript(source: Path, target: Path) -> None:
    text=source.read_text()
    text=text.replace('Pareto-based Multi-Objective Particle Swarm Optimization for Transportation Mode\nChoice Experimental Designs}', 'Pareto-based Multi-Objective Particle Swarm Optimization for\\\\Transportation Mode Choice Experimental Designs}')
    text=text.replace('{figures/pareto_fronts.png}','{fixed_outputs/figures/pareto_fronts.png}').replace('{figures/convergence.png}','{fixed_outputs/figures/convergence.png}').replace('{tables/downstream_rmse.png}','{fixed_outputs/tables/downstream_rmse.png}')
    text=text.replace('\\input{tables/','\\input{fixed_outputs/tables/')
    text=text.replace('\\begin{document}\n\\maketitle','\\begin{document}\n\\input{fixed_outputs/tables/results_macros.tex}\n\\maketitle')
    old='Recent work further suggests that simple variable-step randomized local search can be highly competitive on multi-objective combinatorial problems \\cite{RenEtAl2026}, motivating its inclusion both as a comparator and as a hybrid component.'
    new=old+' A decomposition-based MOPSO with local search has also been proposed for manufacturing feature selection \\cite{HeEtAl2022}; TD-MOPSO-D-LS instead uses a labelled categorical choice-design tensor, mode-specific feasibility, Bayesian MNL objectives, and fixed-budget archive perturbations.'
    text=text.replace(old,new)
    text=text.replace(
        'Each scenario uses a fully reported synthetic prior $\\theta\\sim N(\\mu,\\Sigma)$. Alternative-specific constants are small mode offsets; effects-coded attributes have centered monotone utilities with standard deviations of 0.18 and ASC standard deviations of 0.20. These priors permit a reproducible algorithm benchmark but are not a substitute for pilot estimates. Appendix~\\ref{app:priors} lists all values.',
        'Each scenario uses a fully reported synthetic prior $\\theta\\sim N(\\mu,\\Sigma)$. $\\Sigma$ is diagonal: every off-diagonal covariance is zero, ASC standard deviations are 0.20, and effects-coded-attribute standard deviations are 0.18. Scrambled Sobol points $u$ are clipped to $(10^{-10},1-10^{-10})$, transformed as $z=\\Phi^{-1}(u)$, and mapped to $\\theta=\\mu+zL^{\\mathsf T}$, where $LL^{\\mathsf T}=\\Sigma$. The 16 common search draws use scramble seed 20260715 for every algorithm and design within a scenario--profile block. These priors permit a reproducible algorithm benchmark but are not a substitute for pilot estimates. Appendix~\\ref{app:priors} lists all values.')
    text=text.replace(
        'All algorithms receive the same draws. Selected downstream designs are independently re-evaluated with 128 Sobol draws. The 16-draw search rule is a computational compromise and remains a limitation.',
        'All algorithms receive the same 16 search draws. Selected downstream designs are independently re-evaluated with 128 Sobol draws (the sensitivity outputs and design tables report that reevaluation). The 16-draw search rule is a computational compromise, not a tail-robust integration rule, and remains a limitation.')
    text=text.replace(
        'Target counts distribute the $S$ observations as evenly as integer arithmetic permits over $\\mathcal{L}_{jk}$. The normalized sum of squared deviations is',
        'Target counts distribute the $S$ observations as evenly as integer arithmetic permits over each mode-specific admissible set $\\mathcal{L}_{jk}$. If $S=q|\\mathcal{L}_{jk}|+r$, exactly $r$ levels receive $q+1$ target appearances and the rest receive $q$. The criterion compares sorted observed counts with the sorted $q/q+1$ target multiset, so no particular level is systematically assigned the remainder and remainder allocation is not separately optimized. The normalized sum of squared deviations is')
    text=text.replace(
        'with maximum effects-coded correlation, minimum eigenvalue, and rank retained as diagnostics.',
        'with maximum effects-coded correlation, minimum eigenvalue, and rank retained as diagnostics. If the local information matrix is not full rank at tolerance $10^{-10}$, the implementation assigns $\\kappa=10^{12}$ (hence $f_{COND}=12$); a nonpositive determinant receives D-error $10^6$. The $10^{-10}$ ridge is used only for stable numerical evaluation and never turns a singular candidate into an estimable design.')
    text=text.replace(
        'The rules were specified by the research team for benchmarking and were not validated by an expert panel or respondent pilot. Consequently, entropy, dominance, and realism are described only as survey-quality proxies.',
        'The rules were specified by the research team for benchmarking and were not validated by an expert panel or respondent pilot. Their complete conditions and weights are reported in Appendix Table~\\ref{tab:fixed_realism}. Consequently, entropy, dominance, and realism are described only as survey-quality proxies.')
    text=text.replace(
        'The empirical reference set is the non-dominated union. Indicators are exact two-dimensional hypervolume with reference $(1.1,1.1)$, IGD+, additive epsilon, spacing, archive size, and runtime.',
        'The empirical reference set is the non-dominated union, not a true Pareto front. Indicators are recalculated separately in every scenario--profile block after pooling all algorithms and seeds. They use exact two-dimensional hypervolume with reference $(1.1,1.1)$, IGD+, additive epsilon, spacing, archive size, and runtime. Hypervolume can exceed 1 because the reference point lies beyond the unit-normalized objective square; it is an indicator scale, not a proportion.')
    text=text.replace('\\section{Methodology}',r'''\begin{table}[H]
\centering\scriptsize
\caption{Positioning of the prior decomposition MOPSO--local-search method and TD-MOPSO-D-LS.}
\label{tab:fixed_novelty}
\begin{tabular}{p{3.0cm}p{4.0cm}p{4.0cm}}
\toprule Feature & Prior decomposition MOPSO--LS & TD-MOPSO-D-LS \\
\midrule Decision space & Binary feature subset & Multilevel $S\times J\times K$ categorical tensor \\
Feasibility & Feature inclusion/exclusion & Mode-specific admissible level sets \\
Movement and local search & Problem-specific PSO and feature add/remove & Velocity-free coordinate copying and decreasing admissible-coordinate perturbations \\
Objectives and application & Manufacturing feature selection & Bayesian MNL information and labelled transportation stated-choice diagnostics \\
\bottomrule\end{tabular}\end{table}
\section{Methodology}''')
    marker='\\subsection{Experimental design and statistical analysis}'
    selection=r'''\subsection{Downstream archive-member selection}
For each TD-MOPSO-D and TD-MOPSO-D-LS downstream design, the B--PROB archive is regenerated with 16 common scrambled Sobol draws (seed 20260715). Let $D^*$ be the best observed Bayesian D-error among coordinate exchange, simulated annealing, and the single-objective GA for the same scenario and design seed. We retain archive members with $E_D\geq0.95$ and select the member with minimum probability imbalance. Ties are resolved by dominated-set rate, realism penalty, Bayesian D-error, and a stable design hash. If no member meets the threshold, the minimum Bayesian-D-error archive member is selected and infeasibility is recorded. This external reference is available only after the comparator runs, so this is a retrospective analysis selector rather than a prospective field workflow.
\input{fixed_outputs/tables/fixed_selection_summary.tex}
'''
    text=text.replace(marker,selection+marker)
    start=text.index(marker); end=text.index('\\subsection{Computational environment}',start)
    method=r'''\subsection{Experimental design and statistical analysis}
The main benchmark crosses four scenarios, three profiles, seven algorithms, and 30 reproducible seed-indexed runs, giving $4\times3\times7\times30=2{,}520$ runs. Every algorithm receives 984 objective evaluations including initialization; the same search-time Sobol draw seed and calibrated bounds are used within a scenario--profile block. Seed indices provide reproducible blocks, but algorithms do not share a recorded common initial population. Accordingly, paired-seed results are descriptive blocked comparisons rather than common-random-number evidence; practical effects and bootstrap intervals accompany test statistics.

The downstream study uses 25 selected designs per scenario and method, ten nested response replications, $N\in\{100,300,500\}$, and matched, shifted, and heterogeneous conditions. The heterogeneous condition averages probabilities over 128 widened prior draws before task outcomes are simulated; it is a marginal mixed-probability misspecification stress test, not respondent-level persistent random-coefficient heterogeneity. Downstream RMSE inference aggregates the ten replications to one scenario--design-seed mean before a paired comparison, yielding 100 cluster-level observations per method. Holm correction is applied separately for each stated reference-method family, and median-difference confidence intervals use a 5,000-resample cluster bootstrap with seed 20260715.

The total remains $4\times7\times3\times3\times25\times10=63{,}000$ fitted homogeneous-MNL datasets. Outcomes are coefficient RMSE, bias, 95\% Wald coverage, convergence, and expected log-loss on an independent 80-task validation design. The cluster-robust log-RMSE regression clusters by scenario--design seed. The homogeneous MNL fitted to the heterogeneous condition is deliberately misspecified; no mixed-logit estimation or mixed-logit information optimization is claimed.

'''
    text=text[:start]+method+text[end:]
    replacements=[
        ('tab:main','\\input{fixed_outputs/tables/paper_main_summary.tex}'),
        ('tab:thresholds2','\\input{fixed_outputs/tables/benchmark_threshold_summary.tex}'),
        ('tab:designs','\\begin{landscape}\\scriptsize\\input{fixed_outputs/tables/paper_design_summary.tex}\\end{landscape}'),
        ('tab:downstream2','\\input{fixed_outputs/tables/paper_downstream_n300.tex}'),
        ('tab:abl2','\\begin{landscape}\\scriptsize\\input{fixed_outputs/tables/paper_ablation_summary.tex}\\end{landscape}'),
        ('tab:examples','\\noindent The complete decoded examples, including the rule-check task, are reported in Appendix Table~\\ref{tab:decoded_examples}.'),
    ]
    for label,replacement in replacements: text=replace_table(text,label,replacement)
    for old,new in [('tab:main}','tab:main_performance}'),('tab:thresholds2}','tab:thresholds}'),('tab:designs}','tab:design_summary}'),('tab:downstream2}','tab:downstream}'),('tab:abl2}','tab:ablation}'),('tab:examples}','tab:decoded_examples}')]: text=text.replace(old,new)
    text=text.replace('statistically indistinguishable from simulated annealing in the paired comparison ($p_{Holm}=0.78$),','evaluated with cluster-level rather than response-replication inference (Appendix Table~\\ref{tab:app_downstream_pairwise}),')
    text=text.replace('Under heterogeneous choices, homogeneous-MNL coverage declines for all methods because the fitted covariance does not account for random coefficients; this is model misspecification rather than an optimizer failure.','Under the heterogeneous marginal mixed-probability stress test, homogeneous-MNL coverage declines for all methods because the fitted model does not represent the integrated choice probabilities; this is model misspecification rather than an optimizer failure.')
    text=text.replace('This study revises a transportation MO-PSO paper by aligning every claim with a labelled MNL model, a reproducible code path, common normalization, matched budgets, and downstream simulations.','This study develops and evaluates a transport-specific discrete multi-objective framework for constructing labelled stated-choice designs, using a labelled MNL model, a reproducible code path, common normalization, equal evaluation budgets, and downstream simulations.')
    text=text.replace('An archival DOI should be added after acceptance or public release.','The complete reproducibility package is available from the corresponding author on reasonable request; the fixed analysis is stored in \\texttt{results/fixed/}.')
    extra=r'''\clearpage
\section{Fixed-method configuration and diagnostic rules}
\begin{landscape}\scriptsize
\input{fixed_outputs/tables/fixed_comparator_configuration.tex}
\input{fixed_outputs/tables/fixed_comparator_operators.tex}
\input{fixed_outputs/tables/fixed_dominance_directions.tex}
\input{fixed_outputs/tables/fixed_realism_rules.tex}
\end{landscape}
\section{Corrected inference record}
The fixed comparison in Appendix Table~\ref{tab:app_downstream_pairwise} uses cluster means, not response replications as independent observations.
\section*{Post-abstract revision note}
Following acceptance of the extended abstract, the study was substantially expanded and audited. The revised analysis replaced preliminary proxies with labelled Bayesian MNL information, expanded the benchmark from 360 to 2,520 matched-budget runs, added established algorithmic comparators, and conducted downstream parameter-recovery simulations. Consequently, this paper supersedes the preliminary numerical results.
'''
    text=text.replace('\\begin{thebibliography}{99}',extra+'\\begin{thebibliography}{99}')
    text=text.replace('\\end{thebibliography}',r'''\bibitem{HeEtAl2022} Z. He, H. Hu, M. Zhang, Y. Zhang, and A.-D. Li, ``A decomposition-based multi-objective particle swarm optimization algorithm with a local search strategy for key quality characteristic identification in production processes,'' \emph{Computers \& Industrial Engineering}, vol. 172, 108617, 2022. doi:10.1016/j.cie.2022.108617.
\end{thebibliography}''')
    target.write_text(text)

def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument('--results',type=Path,required=True); parser.add_argument('--paper',type=Path,required=True); args=parser.parse_args()
    output=args.paper/'fixed_outputs'; generate_all(args.results,output); write_extra_tables(args.results,output); build_manuscript(args.paper/'td_mopso_journal_revised.tex',args.paper/'td_mopso_journal_fixed.tex'); write_presentation_summary(args.results,args.paper)

if __name__ == '__main__': main()
