"""Single source of truth for the paper figures and tables: file stem, proposed paper label, placement, title and the
results-page card that holds the tests. Every other place (the results page tags and captions, the placement audit,
the reports) reads labels from here, so a placement change is made once.

Placement is a proposal (placement audit, 2026-12-02); FIGURE_PLAN.md decides.
Order of FIGURES = paper order: main figures first, then appendix figures in card order.
"""

# stem: (label, placement, title, card)
FIGURES = {
    "design": ("Figure 1", "main", "Design", "Design"),
    "failure": ("Figure 2", "main", "More rules, more violations", "Failure vs k"),
    "factor_sizes": ("Figure 3", "main", "How much each change moves a rule's risk", "Verdict"),
    "position": ("Figure 4", "main", "The last rule is the riskiest", "A Position"),
    "task": ("Figure 5", "main", "The task changes which rules break", "D Task"),
    "predictors": ("Figure 6", "main", "The hidden state beats strong text baselines", "Predictors"),
    "order_choice": ("Figure 7", "main", "Choosing the rule order with the probe", "N1 Order choice"),
    "last_mid_type_k": ("Figure A1", "app", "Last minus middle by rule type and k", "A Position"),
    "slot_profiles": ("Figure A2", "app", "Slot profiles at every k", "A Position"),
    "ordering_beyond_slot": ("Figure A3", "app", "Order matters beyond the rule's own slot", "N3 Arrangement"),
    "strict_curve": ("Figure A4", "app", "Strict-prefix append curve", "B Increasing k"),
    "increasing_k": ("Figure A5", "app", "Every added rule raises the others' risk", "B Increasing k"),
    "companions": ("Figure A6", "app", "Companions that matter in every model", "C Companion"),
    "companion_heatmaps": ("Figure A7", "app", "Companion effects, every cell", "C Companion"),
    "task_families": ("Figure A8", "app", "Task families", "D Task"),
    "where_probe_wins": ("Figure A9", "app", "Where H2 beats B2", "Predictors"),
}

# Proposed main-text tables (content defined in the placement audit).
TABLES = {
    "table1": ("Table 1", "main", "The four tested effects: size and how many rule types show one", "Verdict"),
    "table2": ("Table 2", "main", "Predictor performance: NLL and AUROC per predictor and model", "Predictors"),
}


def label(stem):
    return FIGURES[stem][0]
