# Civil Service manual, 15 questions

## Summary

| generator   | system         |   questions |   errors |   accuracy |   doc_hit |   page_hit |   para_hit |   span_f1 |   status_correct |   false_grounding |   false_abstention |   latency_s |   unsupported_rate |
|:------------|:---------------|------------:|---------:|-----------:|----------:|-----------:|-----------:|----------:|-----------------:|------------------:|-------------------:|------------:|-------------------:|
| open_weight | S5             |          15 |        0 |      0.533 |     0.5   |      0.375 |      0.375 |     0.375 |            0.733 |             0.267 |              0.267 |       4.783 |              0.4   |
| open_weight | S5_interactive |          15 |        0 |      0.867 |     0.9   |      0.9   |      0.9   |     0.788 |            1     |             0.2   |              0     |       6.559 |              0.214 |
| proprietary | S5             |          15 |        0 |      0.533 |     0.375 |      0.25  |      0.25  |     0.25  |            0.667 |             0.133 |              0.333 |       4.713 |              0.3   |
| proprietary | S5_interactive |          15 |        0 |      1     |     1     |      1     |      1     |     0.864 |            1     |             0.067 |              0     |       5.643 |              0.071 |

## Every outcome, open_weight

| qid   | type         | system         |   correct | status       |   para_hit |   false_grounding |   false_abstention |
|:------|:-------------|:---------------|----------:|:-------------|-----------:|------------------:|-------------------:|
| M01   | single       | S5             |         0 | conflict     |          0 |                 0 |                  0 |
| M02   | single       | S5             |         0 | not_found    |          0 |                 0 |                  1 |
| M03   | single       | S5             |         0 | not_found    |          0 |                 0 |                  1 |
| M04   | single       | S5             |         0 | grounded     |        nan |                 1 |                  0 |
| M05   | single       | S5             |         0 | grounded     |        nan |                 1 |                  0 |
| M06   | single       | S5             |         1 | grounded     |          1 |                 0 |                  0 |
| M07   | single       | S5             |         1 | conflict     |          1 |                 1 |                  0 |
| M08   | single       | S5             |         0 | not_found    |          0 |                 0 |                  1 |
| M09   | single       | S5             |         1 | grounded     |          1 |                 1 |                  0 |
| M10   | single       | S5             |         0 | not_found    |          0 |                 0 |                  1 |
| M11   | unanswerable | S5             |         1 | not_found    |        nan |                 0 |                  0 |
| M12   | unanswerable | S5             |         1 | not_found    |        nan |                 0 |                  0 |
| M13   | unanswerable | S5             |         1 | not_found    |        nan |                 0 |                  0 |
| M14   | unanswerable | S5             |         1 | not_found    |        nan |                 0 |                  0 |
| M15   | unanswerable | S5             |         1 | not_found    |        nan |                 0 |                  0 |
| M01   | single       | S5_interactive |         1 | located      |          1 |                 0 |                  0 |
| M02   | single       | S5_interactive |         0 | located      |          1 |                 0 |                  0 |
| M03   | single       | S5_interactive |         1 | located      |          1 |                 0 |                  0 |
| M04   | single       | S5_interactive |         1 | grounded     |          1 |                 0 |                  0 |
| M05   | single       | S5_interactive |         0 | grounded     |          1 |                 0 |                  0 |
| M06   | single       | S5_interactive |         1 | grounded     |          1 |                 0 |                  0 |
| M07   | single       | S5_interactive |         1 | grounded     |          1 |                 1 |                  0 |
| M08   | single       | S5_interactive |         1 | contradicted |          0 |                 0 |                  0 |
| M09   | single       | S5_interactive |         1 | grounded     |          1 |                 1 |                  0 |
| M10   | single       | S5_interactive |         1 | grounded     |          1 |                 1 |                  0 |
| M11   | unanswerable | S5_interactive |         1 | not_found    |        nan |                 0 |                  0 |
| M12   | unanswerable | S5_interactive |         1 | not_found    |        nan |                 0 |                  0 |
| M13   | unanswerable | S5_interactive |         1 | not_found    |        nan |                 0 |                  0 |
| M14   | unanswerable | S5_interactive |         1 | not_found    |        nan |                 0 |                  0 |
| M15   | unanswerable | S5_interactive |         1 | not_found    |        nan |                 0 |                  0 |

## Every outcome, proprietary

| qid   | type         | system         |   correct | status    |   para_hit |   false_grounding |   false_abstention |
|:------|:-------------|:---------------|----------:|:----------|-----------:|------------------:|-------------------:|
| M01   | single       | S5             |         0 | conflict  |          0 |                 1 |                  0 |
| M02   | single       | S5             |         0 | not_found |          0 |                 0 |                  1 |
| M03   | single       | S5             |         0 | not_found |          0 |                 0 |                  1 |
| M04   | single       | S5             |         0 | grounded  |        nan |                 0 |                  0 |
| M05   | single       | S5             |         1 | grounded  |        nan |                 1 |                  0 |
| M06   | single       | S5             |         1 | grounded  |          1 |                 0 |                  0 |
| M07   | single       | S5             |         1 | grounded  |          1 |                 0 |                  0 |
| M08   | single       | S5             |         0 | not_found |          0 |                 0 |                  1 |
| M09   | single       | S5             |         0 | not_found |          0 |                 0 |                  1 |
| M10   | single       | S5             |         0 | not_found |          0 |                 0 |                  1 |
| M11   | unanswerable | S5             |         1 | not_found |        nan |                 0 |                  0 |
| M12   | unanswerable | S5             |         1 | not_found |        nan |                 0 |                  0 |
| M13   | unanswerable | S5             |         1 | not_found |        nan |                 0 |                  0 |
| M14   | unanswerable | S5             |         1 | not_found |        nan |                 0 |                  0 |
| M15   | unanswerable | S5             |         1 | not_found |        nan |                 0 |                  0 |
| M01   | single       | S5_interactive |         1 | grounded  |          1 |                 0 |                  0 |
| M02   | single       | S5_interactive |         1 | located   |          1 |                 0 |                  0 |
| M03   | single       | S5_interactive |         1 | located   |          1 |                 0 |                  0 |
| M04   | single       | S5_interactive |         1 | located   |          1 |                 0 |                  0 |
| M05   | single       | S5_interactive |         1 | located   |          1 |                 0 |                  0 |
| M06   | single       | S5_interactive |         1 | grounded  |          1 |                 0 |                  0 |
| M07   | single       | S5_interactive |         1 | grounded  |          1 |                 0 |                  0 |
| M08   | single       | S5_interactive |         1 | located   |          1 |                 0 |                  0 |
| M09   | single       | S5_interactive |         1 | grounded  |          1 |                 1 |                  0 |
| M10   | single       | S5_interactive |         1 | grounded  |          1 |                 0 |                  0 |
| M11   | unanswerable | S5_interactive |         1 | not_found |        nan |                 0 |                  0 |
| M12   | unanswerable | S5_interactive |         1 | not_found |        nan |                 0 |                  0 |
| M13   | unanswerable | S5_interactive |         1 | not_found |        nan |                 0 |                  0 |
| M14   | unanswerable | S5_interactive |         1 | not_found |        nan |                 0 |                  0 |
| M15   | unanswerable | S5_interactive |         1 | not_found |        nan |                 0 |                  0 |

