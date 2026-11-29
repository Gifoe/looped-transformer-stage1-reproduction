# Huginn K32 MMLU answer-slot diagnostic

This exploratory score replay uses the three sealed official MMLU runs and the 14,042 ordered questions across 57 subjects. All four candidates are single-character answers A through D. Each fit uses other subjects' unlabelled score differences. Gold labels enter only when computing accuracy. The registered accuracy analysis and its decision are unchanged. [Registered analysis](PRESPECIFIED_MMLU.WESTE.json)

For a pair of fixed checkpoints, subtract each question's mean from the four-dimensional score difference. For subject $s$, estimate a single four-dimensional shift by taking the mean of these centred differences on all questions outside $s$. Apply that shift to Native's held-subject scores or subtract it from the controller's held-subject scores. Because the offset is estimated separately for each held subject, the squared-difference fraction is evaluated on held-out subjects. It describes changes in the four scores and has no causal interpretation.

| Controller against Native | Controller correct | Native plus offset | Controller minus offset | Centred squared difference removed | Offset-only vs controller slot disagreements |
| --- | ---: | ---: | ---: | ---: | ---: |
| HumanGold | 3,717 | 3,982 | 3,882 | 41.15% | 5,483 |
| ZeroLabel | 3,786 | 3,788 | 3,987 | 45.97% | 4,754 |

Native answers 4,242 correctly. Native predicts A on 5,518 questions. HumanGold predicts A on 8,198 and ZeroLabel on 9,209, against 3,222 gold A labels. For ZeroLabel, adding the offset to Native gives almost the same total correct as the observed controller and changes 4,754 predicted letters relative to that controller. Subtracting the offset from ZeroLabel recovers 201 net correct answers relative to the observed controller, leaving 255 fewer correct than Native. The offset is a score-level replay. Estimating the effect of slot identity separately from option content requires rotating options on the same checkpoints and matching the inference seeds.

The raw and length-normalized calculations coincide because all four answer strings contain one character. Every original answer and correctness bit was recomputed from scores. A separate standard-library implementation reproduced both replays' correct counts and slot histograms for each controller against Native. The script uses no model forward and can run with CUDA hidden. [Reproducer](audit_mmlu_slot_shift.py) · [Run and input hashes](MMLU_SLOT_SHIFT.WESTE.json)
