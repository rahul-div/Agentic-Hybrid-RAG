## 0.758 RecShip

| ITE SOU   | ITE SOU   | DE   | AVAILTOS   | SCHEDSHI   | SCHEDARR   | Q    | PRIMAR   | PLANARRIVS   | SEQN   | HEADERSE   |
|-----------|-----------|------|------------|------------|------------|------|----------|--------------|--------|------------|
| M         | RCE       | ST   | HIPDATE    | PDATE      | IVDATE     | TY   | YITEM    | EQNUM        | UM     | QNUM       |
| FG 1      | PL        | W H  | 6/10/2022  | 6/10/2022  | 6/11/2022  | 10 0 | FG2      | 1            | 2      | 2          |
| FG 2      | PL        | W H  | 6/1/2022   | 6/1/2022   | 6/2/2022   | 10 0 | FG1      | 1            | 1      | 1          |
| FG 1      | WH        | DC   | 6/10/2022  | 6/10/2022  | 6/11/2022  | 30   | FG1      | 0            | 2      | 2          |
| FG 1      | WH        | DC   | 6/11/2022  | 6/11/2022  | 6/12/2022  | 10 0 | FG2      | 1            | 3      | 2          |
| FG 2      | WH        | DC   | 6/10/2022  | 6/10/2022  | 6/11/2022  | 10 0 | FG1      | 1            | 1      | 1          |

A 1-Jun

PL

WH 1-Jun

DC

1-Jun

100

100

2-Jun

3-Jun

Covdurscheddate = 4th June Covdurscheddate = 7th June

PO = 300

100

100

4-Jun

PO =300

¾Jun

100

100

5-Jun

6-Jun

FG1

Circular supersession at all locations with Coverage duration and inventory visibility(Splitordersw = 1) and MPSRule =1 (Coverage) with Date sensitive inventory

Circular supersession supports date sensitive inventory as If Item: PerishableSw is set to Yes for an item, then the Supersession relationships that are defined for that item will be respected and expiration date is considered. FG2 =100 FG1 =300 FG1 =100

3

1

2

<!-- image -->

Transportation Lead Time = 1 day from PL to WH and from WH to DC.

ProductionMethod. Splitordersw = 1 for the production method at plant

Daily capacity = 100 for resource modelled on production step at plant

MPS Rule = 1 (coverage)

MPS Covdur = 3 days

ProductionMethod: MinQty = 300

ProductionMethod: IncQty = 200

Shelf life duration on FG1@PL = 30 Days

Minimum Shelf life duration on FG1@DC = 3 days

In this scenario, there is independent demand placed (priority1) of 300 units of FG1@DC on D9, which places PlanShip demand on D7 at plant. The stock available is about to drop below zero, so the supply is needed on D7. Calculate Master Plan ensures that there is no coverage duration starting before 3 days from D7 first and then after 3 days from D7. Therefore, it tries to plan the minimum order of 300 on D7 as there is no minimum order created by loading the resources from D4 to D6, as daily capacity of resource is 100/Day. It creates a plan order of 300 units on D7 and the coverage duration starts on D7. In this case, ProductionMethod: SplitOrderSw is set to 1 so Deep Tree splits the orders by creating planned orders in each bucket which are 100 each on D5, D6, and D7, with Expdate as D35, D36, and D37 respectively by adding 30 days of shelf-life duration on SchedDate of each planOrders.

8-Jun 9-Jun

10-Jun 11-Jun

12-Jun

There is one more independent demand placed on FG1@DC of 100 units on D11 (priority 2) which places PlanShip demand on D9 at plant and supply is needed on the same date. The supply need date falls in the coverage duration that starts on D7 where the minimum quantity is already created. Therefore, DeepTree looks back for 3 days before D7 and tries to create minimum order of 300 on D4 to meet the PlanShip demand placed on D9, since there is one plan order for a supply method for each coverage duration.

In this case, ProductionMethod:SplitOrderSw is set to 1, so Deep Tree splits the orders by creating the planned orders in each bucket, so that once the next demand is placed on D5 at plant for FG2. It has visibility of split plan orders which are created on D2, D3, and D4 with quantity 100 each of FG1 and since circular supersession is defined between FG1 and FG2, it consumes earliest available supply which is on D2 by creating plan proxy inventory of quantity 100.

