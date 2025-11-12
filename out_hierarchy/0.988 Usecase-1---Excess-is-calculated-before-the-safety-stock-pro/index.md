## 0.988 Usecase 1 - Excess is calculated before the safety stock profile.

The safety stock at FG1@DC has a quantity of 10 from 7th May.

There is a CustOrder quantity of 25 on 5th May. The earliest possible supply is on 6th May (lotsize is enabled as 20).

|           |   5th May |   6th May |   7th May |   8th May |   9th May |   10th May |   11th May |   12th May |
|-----------|-----------|-----------|-----------|-----------|-----------|------------|------------|------------|
| IndDmd    |        25 |         0 |         0 |         0 |         0 |          0 |          0 |          0 |
| ProjOH    |         0 |         0 |        15 |        15 |        15 |         15 |         15 |         15 |
| TotSupply |         0 |        40 |         0 |         0 |         0 |          0 |          0 |          0 |
| SS        |         0 |         0 |        10 |        10 |        10 |         10 |         10 |         10 |
| ProjAvail |         0 |        15 |         5 |         5 |         5 |          5 |          5 |          5 |
| ProjEOH   |         0 |        15 |        15 |        15 |        15 |         15 |         15 |         15 |

