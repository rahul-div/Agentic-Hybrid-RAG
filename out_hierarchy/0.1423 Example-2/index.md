## 0.1423 Example 2

Taking the same load details and changeover loss as in Example 1, you have the reduced production capacity loss in the optimize mode.

The load details on the resource are as follows:

| Date   | 3/3   | 3/3   | 3/3   | 3/3   | 3/4   | 3/4   | 3/4   | 3/4   |
|--------|-------|-------|-------|-------|-------|-------|-------|-------|
| Family | F1    | F2    | F2    | F1    | F1    | F3    | F3    | F2    |
| SKU    | S1    | S2    | S22   | S11   | S1    | S3    | S33   | S2    |

Based on the Prioritize production families logic, if the process loads F1, F2, and F3 on 3/3, 3/4, and 3/5 respectively, the changeover capacity loss incurred is as follows:

| Date   | Family loaded   | FromFamily   | ToFamily            |   CapacityLoss after optimizing | Capacity loss before optimizing   |
|--------|-----------------|--------------|---------------------|---------------------------------|-----------------------------------|
| 3/3    | F1              | ?            | F1                  |                               0 | 1600                              |
| 3/4    | F2              | F1           | F2                  |                            1000 | 700                               |
| 3/5    | F3              | F2           | F3                  |                             500 |                                   |
|        |                 |              | Total capacity loss |                            1500 | 2300                              |

Therefore, the overall capacity loss incurred for this period is reduced from 2300 to 1500.

