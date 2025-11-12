## 0.732 RecShip

As LoaDur and UnloadDur is defined as 1 day each on sourcing of new item so SchedShipDate is calculated as D3, departure date as D4, delivery date as D5 and SchedArrivDate is calculated as D6 for RecShip generated for old item from PLANT to WH as shown in this example since this RecShip is generated based on the PlanShip demand on the new item which is supersedable so PlanArrivSeqNum displays as 1.

When RecShip has PlanArrivSeqNum as 0 which means RecShip is generated for excess supply of old item as shown below whose SchedShipDate and DepartureDate is D6, DeliveryDate and SchedArrivDate is D7 with PlanArrivSeqNum = 0 as it considered sourcing parameters from old item sourcing where LoadDur and UnloadDur is defined as 0.

| IT E    | SO     | D    | AVAILTO              | SCHEDS               | DEPART               | DELIVE                | SCHEDA               | Q     | PLANARRI   | PRIMA   | PRIMAR    | T    |
|---------|--------|------|----------------------|----------------------|----------------------|-----------------------|----------------------|-------|------------|---------|-----------|------|
|         | UR CE  | ES T | SHIPDAT E            | HIPDAT E             | UREDAT E             | RYDAT E               | RRIVDAT E            | T Y   | VSEQNU M   | RYITE M | YITEMQT Y | Y PE |
| M F G 2 | PLA NT | W H  | 04/03/20 21 00:00:00 | 04/03/2 021 00:00:00 | 04/04/20 21 00:00:00 | 04/05/ 2021 00:00:0 0 | 04/06/20 21 00:00:00 | 2 0 0 | 1          | FG1     | 200       | 4    |
| F G 2   | WH     | D C  | 04/06/20 21 00:00:00 | 04/06/2 021 00:00:00 | 04/06/20 21 00:00:00 | 04/07/ 2021 00:00:0 0 | 04/07/20 21 00:00:00 | 1 0 0 | 0          | FG2     | 100       | 4    |

