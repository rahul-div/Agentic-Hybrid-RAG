## 2.282 Step by Step

Specify the Step-by-Step duration in days. If the Calculate Master Plan process cannot meet an independent demand on time or early, it tries to meet it late. The date is calculated as:

NeedDate + (1 * Step by Step)

The algorithm tries to meet the demand in multiples of Step-by-Step until it meets the demand or moves past the Meet Late Durations.

