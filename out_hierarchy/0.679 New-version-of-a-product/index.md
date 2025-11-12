## 0.679 New version of a product

In this scenario, your company moves from one version of a base product to another version. Usually you make this move because of formula, packaging, or labeling changes. When you make this move, you still forecast the same base version of the product, but produce and ship a new version of the product. In this case, you want to consume the entire older version before planning the production and shipping of the newer version.

The following example illustrates how Supersession manages the transition from one version of a base product to another version.

In this example, the DFU forecast for the base product is as follows:

| DFU base forecast   | 10   | 20   | 10   | 30   | 20   | 30   | 10   | 40   | 50   | 0   |
|---------------------|------|------|------|------|------|------|------|------|------|-----|

Based on this DFU forecast, the base DFU is mapped only to the Old Razor A. The marketing department decides to introduce a new version of the razor (New Razor B). Marketing has decided to launch this new razor on 5/5. In this case, the planner sets up the DFU-to-SKU map in such a way that the forecast for the base Old Razor A DFU nows map to the New Razor B SKU starting on 5/5. As a result, there is forecast for the Old Razor A SKU only until 5/4, and from 5/5 onwards, the forecast switches over to the New Razor B SKU, as shown in the following table:

|          |   5/1 |   5/2 |   5/3 |   5/4 |   5/5 |   5/6 |   5/7 |   5/8 |   5/9 |   5/10 |
|----------|-------|-------|-------|-------|-------|-------|-------|-------|-------|--------|
| DFU base |    10 |    20 |    10 |    30 |    20 |    30 |    10 |    40 |    50 |      0 |

You must now set up a Supersession relationship between the Old Razor and New Razor to indicate that the inventory of the Old Razor A SKU can be used to meet the demand for New Razor B SKU. You can do this by adding a row in the Supersession table, as follows:

|                          |   5/1 |   5/2 |   5/3 |   5/4 |   5/5 |   5/6 |   5/7 |   5/8 |   5/9 |   5/10 |
|--------------------------|-------|-------|-------|-------|-------|-------|-------|-------|-------|--------|
| SKU Old Razor A forecast |    10 |    20 |    10 |    30 |     0 |     0 |     0 |     0 |     0 |      0 |
| SKU New Razor B forecast |     0 |     0 |     0 |     0 |    20 |    30 |    10 |    40 |    50 |      0 |

In this case, the effectivity (Eff) column indicates that the supplies of the Old Razor can be used to meet the demand of the New Razor starting on 5/5.

Now, assume that the inventory level of Old Razor (on-hand quantity) is 150 units. When Calculate Master Plan runs with the Supersession modeling, it consumes 70 units of on-hand inventory of Old Razor to meet the demand of Old Razor (until 5/4) leaving 80 units remaining. These 80 units of the old product can be used to meet the demand of the new product until 5/8 (20 on 5/5, 30 on 5/6, 10 on 5/7, and 20 of the 40 units of demand on 5/8).

For SKU:Item = Old Razor A, with SKU:OH = 150, the results are as follows:

| Item        | Alt-Item    | Loc   | Eff   | Disc   | Alt-Item- Priority   | Dmd-Usage-Rule   |
|-------------|-------------|-------|-------|--------|----------------------|------------------|
| New Razor B | Old Razor A |       | 5/5   |        |                      |                  |

For SKU:Item = New Razor B, with SKU:OH = 150 of item A, the results are as follows:

|               |   5/1 |   5/2 |   5/3 |   5/4 |   5/5 |   5/6 |   5/7 |   5/8 |   5/9 |   5/10 |
|---------------|-------|-------|-------|-------|-------|-------|-------|-------|-------|--------|
| Demand        |    10 |    20 |    10 |    30 |     0 |     0 |     0 |     0 |     0 |      0 |
| Replenishment |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |     0 |      0 |

The projection Proxy Supply displays the supply of Razor A that is used to satisfy the demand of Razor B.

