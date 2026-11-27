# Evidence-based EDA findings

1. The target is imbalanced: Severity 2 accounts for 79.67% (6,156,981) of 7,728,394 records, while Severity 1 is 0.87% and Severity 4 is 2.65%; macro F1 and per-class recall are therefore required.

2. California has the largest record count (1,741,433, 22.53%), followed by Ohio and Florida; geographic concentration should be considered when interpreting generalization.

3. The most frequent parsed start hour is 07:00 (587,472 records); the hour feature is meaningful and must be derived with mixed-format timestamp parsing.

4. December has the largest monthly count (847,343), while July has the smallest (512,335); seasonal/time features are justified but should not be interpreted causally.

5. Fair is the most common recorded weather condition (2,560,802), followed by Mostly Cloudy (1,016,195); rare weather categories need unknown-category handling.

All counts above were aggregated over the complete 7,728,394-row CSV. The plotting frame is only a documented 75,000-row representative frame used for visual rendering.
