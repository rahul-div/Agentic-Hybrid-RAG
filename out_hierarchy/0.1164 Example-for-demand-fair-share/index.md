## 0.1164 Example for demand fair-share

There is a supply of 1000 units of FG. There are five demands in the group. All demands have the same priority. The demand quantities are as follows:

- l D1: 100 units
- l D2: 200 units

With Fairshare enabled &amp; Slice Factor = 10

Without Fairshare

1000

1000

1FG

1FG

100

200

70

140

- l D3: 300 units

- l D4: 400 units

- l D5: 500 units

1FG

100

1FG

100|

300

210

1FG 200

Partially MET Partially MET

200

Met

400

280

300

1FG

1FG 300

1FG 400

Met

400

Met

No Supply

1FG 500

1FG 500

Partially MET

Unmet

Partially MET

If fair-share is not enabled, the demands are met as shown in the following diagram:

<!-- image -->

If fair-share is enabled and a slice factor of 10 is specified, each demand is split into 10 slices, that is, D1 is split into 10 slices of 10 units each, D2 into 10 slices of 20 units each, and so on. In the first iteration, the demand quantity of the first slice of all demands is met. The demand quantity met in the first iteration is as follows:

- l D1: 10 units (Original demand quantity / Slice Factor )

- l D2: 20 units

- l D3: 30 units

- l D4: 40 units

- l D5: 50 units

In subsequent iterations the process tries to meet the demand quantity in each slice of all demands, till the entire supply is utilized. In this example, by the end of the seventh iteration the supply of 1000 units is utilized completely and the demands are met as shown in the following diagram:

LPOpt

<!-- image -->

To enable this feature, you can use the following tables:

1FG

1FG

300

- l The LPLayer table to group the demand orders into layers.
- l The LPDmdBands table to share the limited supply, on a percentage basis, across the demand orders within a layer.

When creating an objective set in the Define Optimization Goals process page, enter the Maximize demand fairshare for layer - by bucket, then band objective to minimize the amount of demand that is not satisfied by fair-sharing.

