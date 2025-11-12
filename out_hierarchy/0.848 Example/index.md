## 0.848 Example:

For an item XX at 'A' location, consider the following factors:

- l Shelf life duration = 30 days
- l Minimum shelf life duration = 7 days.
- l Safety stock level of 100 units must be maintained from on hand post, that is, 3/31/2008. No other demands are present for this SKU.

|             |   03/3 1/08 |   04/0 7/08 |   04/1 4/08 |   04/2 1/08 |   04/2 8/08 |   05/0 5/08 |   05/1 2/08 |   05/1 9/08 |   05/2 6/08 |   06/0 2/08 |   06/0 9/08 |   06/1 6/08 |   06/2 3/08 |
|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
| CONee dUnit |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |

|             |   03/3 1/08 |   04/0 7/08 |   04/1 4/08 |   04/2 1/08 |   04/2 8/08 |   05/0 5/08 |   05/1 2/08 |   05/1 9/08 |   05/2 6/08 |   06/0 2/08 |   06/0 9/08 |   06/1 6/08 |   06/2 3/08 |
|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|-------------|
| FONee dUnit |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |
| PlanOr ders |         100 |           0 |           0 |         100 |           0 |           0 |         100 |           0 |           0 |           0 |         100 |           0 |           0 |
| ProjOH      |           0 |         100 |         100 |         100 |         100 |         100 |         100 |         100 |         100 |         100 |         100 |         100 |         100 |
| SSNeed Unit |         100 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |
| ProjAv ail  |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |           0 |
| Unuse OH    |           0 |           0 |           0 |         100 |           0 |           0 |         100 |           0 |           0 |           0 |         100 |           0 |           0 |
| ExpOH       |           0 |           0 |           0 |           0 |         100 |           0 |           0 |         100 |           0 |           0 |           0 |         100 |           0 |

Safety stock (SSNeedUnit) is needed on 3/31/08. The plan order is created in the week of 3/31/08 (SchedDate on 4/1/08 as capacity starts from 3/31/08). The ProjOH is displayed as 100 from the week of 4/7/08 (since it is weekly calendar). The plan order with SchedDate 4/1/08 (in the week of 3/31/08), expires exactly after the shelf life duration of 30 days, that is, on 5/1/08 (in the week of 4/28/08). However, it becomes unusable exactly before minimum shelf life from shelf life duration, that is, on 4/24/08 (in the week of 4/21/08). Therefore, the supply created to maintain the stock level becomes unusable on 4/24/08, that is, in the week of 4/21/08.

UnuseOH is 100 in the same week. A new plan order is created on 4/24/08 (in the week of 4/21/08) as the previous plan order becomes unusable. For safety stock demand only, create a supply by considering unusable date and not the expiration date. In summary, while creating the supply for safety stock demand only, supply is created so that the supply unusable date is on or after the demand requirement expiration date. For other type of demands, supply is created so that the supply expiration date is on or after the demand requirement expiration date.

The plan order with SchedDate 4/24/08 (in the week of 4/21/08) expires on 5/24/08 (in the week of 5/19/08) and becomes unusable on 5/17/08 (in the week of (5/12/08). At this point of time again a new plan order is created to maintain the ProjAvail to zero level. This occurs until the end of horizon. A level of safety stock is maintained by considering the minimum shelf life.

