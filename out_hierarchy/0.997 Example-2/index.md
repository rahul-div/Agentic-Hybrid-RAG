## 0.997 Example 2

SSCovDur is set to 6 days in the SKUEffInventoryParam with Eff date as 10th June and MOVEIN\_SUPPLY\_ DAYS =2 days.

| FG/DC     | 7th   | 8th June   | 9th June   | 10th June   | 11th June   | 12th June   | 13th June   | 14th June   | 15th June   | 16th June   | 17th June   |
|-----------|-------|------------|------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
| FG/DC     | June  |            |            |             |             |             |             |             |             |             |             |
| Forecast  |       |            |            | 1           |             |             | 2           |             |             | 18          |             |
| ProjOH    |       |            |            |             | 1           | 20          | 20          | 18          | 18          | 18          | 0           |
| SS        |       |            |            | 20          | 20          | 20          | 18          | 18          | 18          | 0           | 0           |
| TotDmd    |       |            |            | 1           |             |             | 2           |             |             | 18          |             |
| TotSupply |       |            |            | 21          | 20          |             | 0           |             |             | 0           |             |
| ProjEOH   |       |            |            | 1           | 20          | 20          | 18          | 18          | 18          | 0           | 0           |

Here, the supply corresponding to the demand of 13th June could only be moved to 11th June as the move in supply days is configured as 2 days.

