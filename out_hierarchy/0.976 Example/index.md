## 0.976 Example

The following example describes how the safety stock values are published to the SKUEffInventoryParam and SSBand tables.

Suppose the following SKUs are available in the IOSKUPerformance table:

| Item   | Loc   | Eff      |   ApprovalStatus |   AcceptedTarget |   LeadTimeDmd |   MeanDailyDmd |
|--------|-------|----------|------------------|------------------|---------------|----------------|
| A      | B     | 1/1/2015 |                1 |             3000 |           100 |             20 |
| A      | B     | 2/1/2015 |                2 |             7000 |           200 |             30 |
| A      | B     | 3/1/2015 |                4 |             6000 |           500 |             40 |

If you select the As Coverage Duratio n or As Quantity option, this process publishes the safety stock value to the SKUEffInventoryParam table in terms of quantity and coverage duration (for SKU: ReplenType = 4 or 5 ), as follows:

| Item   | Loc   | Eff      |   MinSSQty |   SSCovDur |
|--------|-------|----------|------------|------------|
| A      | B     | 1/1/2015 |       3000 |        200 |
| A      | B     | 3/1/2015 |       6000 |        300 |

Suppose you have specified the following values on the Dynamic Safety Stock process page:

| Lower Bound   | Inputs Upper Bound   | Number of Bands   |   Band Distribution |
|---------------|----------------------|-------------------|---------------------|
| 20            | 80                   | 4                 |                  20 |
|               |                      |                   |                  40 |

| Lower Bound   | Inputs Upper Bound   | Number of Bands   | Band Distribution   |
|---------------|----------------------|-------------------|---------------------|
|               |                      |                   | 60.0 80.0           |

If you select the Safety Stock as Bands option, this process publishes the safety stock value to the SSBands table in terms of quantity and coverage bands (for SKU: ReplenType = 4 or 5 ), as follows:

| Ite m   | Lo c   | Eff       |   Ty pe |   BandLe vel | BandQty (=(Band Distribution/100)* SKUEffInventoryParam. MinSSQty))   | BandCovDur (=(Band Distribution/100)* SKUEffInventoryParam.S SCovDur))   |
|---------|--------|-----------|---------|--------------|-----------------------------------------------------------------------|--------------------------------------------------------------------------|
| A       | B      | 1/1/20 15 |       1 |            4 | 600 (=(20/100)*3000))                                                 | 30 (=(20/100)*200))                                                      |
| A       | B      | 1/1/20 15 |       1 |            3 | 1200                                                                  | 60                                                                       |
| A       | B      | 1/1/20 15 |       1 |            2 | 1800                                                                  | 90                                                                       |
| A       | B      | 1/1/20 15 |       1 |            1 | 2400                                                                  | 120                                                                      |
| A       | B      | 3/1/20 15 |       1 |            4 | 1200                                                                  | 30                                                                       |
| A       | B      | 3/1/20 15 |       1 |            3 | 2400                                                                  | 60                                                                       |
| A       | B      | 3/1/20 15 |       1 |            2 | 3600                                                                  | 90                                                                       |
| A       | B      | 3/1/20 15 |       1 |            1 | 4800                                                                  | 120                                                                      |

The publish options update the following tables and columns:

| Publish Option              | Output table         | Output column   |
|-----------------------------|----------------------|-----------------|
| Time Effective Safety Stock |                      |                 |
| As Coverage Duration        | SKUEffInventoryParam | SSCovDur        |

| Publish Option                                       | Output table         | Output column                                                                                                 |
|------------------------------------------------------|----------------------|---------------------------------------------------------------------------------------------------------------|
| As Quantity                                          | SKUEffInventoryParam | MinSSQty                                                                                                      |
| Safety Stocks as Bands                               | SSBand               | l BandQty if the As Quantity option is selected. l BandCovDur if the As Coverage Duration option is selected. |
| Non Time Effective Safety Stock as Coverage Duration | SKUSafetyStockParam  | SSCov                                                                                                         |

Note : The safety stock from these options are used by the LP/MAP, LP, and DT/SPARQ solvers.

