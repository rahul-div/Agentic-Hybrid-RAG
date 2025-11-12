## 0.854 Resource details table

| Item   | Res   | Loc   |   SupplyType | ProductionMethod   | WhenLoaded   |   LoadQty | ExpDate   |
|--------|-------|-------|--------------|--------------------|--------------|-----------|-----------|
| XX     | RESA1 | YY    |            2 | MFGXXYYONE1        | 4/26/08      |        25 | 11/24/08  |
| XX     | RESA1 | YY    |            2 | MFGXXYYONE1        | 4/27/08      |        25 | 11/24/08  |
| XX     | RESA1 | YY    |            2 | MFGXXYYONE1        | 5/26/08      |        25 | 11/24/08  |
| XX     | RESA1 | YY    |            2 | MFGXXYYONE1        | 5/27/08      |        25 | 11/24/08  |

The daily capacity is 25 units. Due to capacity constraints (capacity was already booked by other demands from 4/28/08 to 5/25/08 and from 5/28/08 to 8/1/08) it has loaded a plan order on 4/26/08, 4/27/08, 5/26/08, and 5/27/08. Typically this happens when ProductionMethod:LoadOpt is variable loading (1). You may feel that the earliest scheddate of the plan order can be 4/28/08 (due to shelf life requirements), though it started loading from 4/26/08. However, the shelf life duration starts once manufacturing of product or finished item is completed (in this case, 5/28/08) but not when it is started to manufacture (in this case, 4/26/08).

Even though if you do not want to start the manufacturing as in this case, the maximum start duration (ProductionMethod:MaxStartDur) can be set on a production method. Maximum start duration is the value that constrains the generation of planned orders relative to their Capacity Plan Finish Date. Maximum start duration is the maximum duration allowed between the Capacity Plan Finish Date and the start date of a planned order. In this case, manufacturing does not even start before a certain period depending on the maximum start duration specified.

