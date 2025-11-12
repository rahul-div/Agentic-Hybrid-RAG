## 0.989 Pegging

| DMDIT EM   | DMDL OC   | DMDNEED DATE   |   DMDT YPE |   DMDPEG QTY |   SUPPLYPE GQTY | SUPPLYI TEM   | SUPPLY LOC   | SUPPLYAVAIL DATE   |
|------------|-----------|----------------|------------|--------------|-----------------|---------------|--------------|--------------------|
| 1TES_ FG1  | 1TES_ DC1 | 05-05-2016     |          1 |           25 |              25 | 1TES_FG1      | 1TES_ DC1    | 06-05-2016         |
| 1TES_ FG1  | 1TES_ DC1 | 01-01-1970     |         12 |           15 |              15 | 1TES_FG1      | 1TES_ DC1    | 06-05-2016         |
| 1TES_ FG1  | 1TES_ DC1 | 01-01-1970     |          3 |           20 |              20 | 1TES_FG1      | 1TES_ DC1    | 17-05-2016         |

On 6th May, the excess is calculated as 15. On 7th May, SS is 10, hence ProjAvail is displayed as 5. In pegging, as excess is calculated before the safety stock profile, it will not split again. Hence, DmdType 12 displays the SupplyPegQty as 25.

Usecase 2 - Safety stock on the same day as Excess.

The safety stock at FG1@DC has a quantity of 10 from 6th May.

There is a CustOrder quantity of 25 on 5th May. The earliest possible supply is on 6th May (lotsize is enabled as 20).

|           |   5th May |   6th May |   7th May |   8th May |   9th May |   10th May |   11th May |   12th May |
|-----------|-----------|-----------|-----------|-----------|-----------|------------|------------|------------|
| IndDmd    |        25 |         0 |         0 |         0 |         0 |          0 |          0 |          0 |
| ProjOH    |         0 |         0 |        15 |        15 |        15 |         15 |         15 |         15 |
| TotSupply |         0 |        40 |         0 |         0 |         0 |          0 |          0 |          0 |
| SS        |         0 |        10 |        10 |        10 |        10 |         10 |         10 |         10 |
| ProjAvail |         0 |         5 |         5 |         5 |         5 |          5 |          5 |          5 |
| ProjEOH   |         0 |        15 |        15 |        15 |        15 |         15 |         15 |         15 |

