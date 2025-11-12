## 0.1537 Notes :

- l In case of VLL, if ActionAllowedSw = 0 or 1, the inherited expiration date from the source supply populated by Calculate Master Plan in RevisedExpDate is considered.
- l In case of scheduled receipts:
- l In case of a purchase order, which is considered as an inventory on DueDate by Calculate Master Plan, if the ExpDate is considered as the defined as valid expiration date, then it will be considered in the planning irrespective of ActionAllowedSw .

|   InheritExpDateSw |   ActionAllowedSw | Column from which expiration date is considered in Deep tree   |
|--------------------|-------------------|----------------------------------------------------------------|
|                  1 |                 0 | RevisedExpDate                                                 |
|                  1 |                 1 |                                                                |
|                  0 |                 0 | ExpDate                                                        |
|                  0 |                 1 | RevisedExpDate                                                 |

Example 1: DSI inheritance with multi-sourcing and by-product

Consider a scenario with an independent demand of SKU FG1 at C location of 100 units due on 11 October and 14 October. Assume that the demand on 11 October has a higher priority than the demand on 14 October. The lead time from the A to B and B to C is 1 day respectively.

MP\_SI\_5.101\_1RM

MP\_SI\_5.101\_1A

MP\_SI\_5.101\_1SFG1

MP\_SI\_5.101\_1A

MP\_SI\_5.101\_1SFG1

MARC-MP\_SI\_5.101\_1B

MP\_SI\_5.101\_1FG1

MP\_SI\_5.101\_1B

MP\_SI\_5.101\_1FG1

MP\_SI\_5.101\_1C

1-Oct

100

PlanPurch

DepDmd

PlanOrder

100

100

PlanPurch

PlanOrder

DepDmd

No Capacity on the resource

100

<!-- image -->

All the items in the network are perishable with a shelf life duration at the highest level of the network (RM at A) of 13 days and a minimum shelf life duration at the lowest level of SKU (FG1 at C) of 8 days.

With BOM:InheritExpDateSw =1 and BOM:PropagateReqExpDateSw =1 for all the subordinates and items, the solver can propagate the freshness requirement from demands through the BOM to subordinates, and the expiry date from the subordinates through the BOM to the parent items.

| Item               | Loc             | Subord             | InheritExpDateSw   | PropagateReqExpDateSw   |
|--------------------|-----------------|--------------------|--------------------|-------------------------|
| MP_SI_5.101_ 1SFG1 | MP_SI_ 5.101_1A | MP_SI_5.101_ 1RM   | Y                  | Y                       |
| MP_SI_5.101_ 1FG1  | MP_SI_ 5.101_1B | MP_SI_5.101_ 1SFG1 | Y                  | Y                       |
| MP_SI_5.101_ 1FG2  | MP_SI_ 5.101_1B | MP_SI_5.101_ 1SFG1 | Y                  | Y                       |

Since the independent demand of FG1 at C is on 11 October and the minimum shelf life duration is 8 days, the demand ExpDate (Freshness requirement) = 11 October + 8 D = 19 October.

The solver creates a plan purchase of 100 units for RM at A that has a SchedDate on 07 October by considering the freshness requirement of finished goods at C, so that the expiration date is calculated as 07 October + 13 D = 20 October. A plan order of 100 units is created for SFG1 at A on 8 October with expiration date as 20 October, a plan arrival from A to B on 09 October is created with expiration date as 20 October, and a plan order for FG1 at B on 10 October is created with expiration date as 20 October. Another plan arrival is created from B to C on 11 October with expiration date as 20 October.

The demand requirement expiration date (freshness requirement) of an independent demand is propagated to the raw material and the expiration date of the raw material supply is inherited by all the downstream supply. If a co-product or by-product is defined, the co-product or by-product supply is created with the same expiration date as that of the main item.

Similarly, the second independent demand on 14 October is processed.

Demand

Supply

MP\_SI\_5.102\_1RM

MP\_SI\_5.102\_18

Demand

Supply

100 PlanPurch

MP\_SI\_5 102\_1RM

100

PlanPurch

MP\_SI\_5.102\_1RM

100

PlanPurch

MP\_SI\_5.102\_1RM

DepDmd

Example 2: DSI inheritance with Multi-pack and Processed FG

100

PlanOrder

MP\_SI\_5.102\_1SFG2

100

PlanOrder

MP\_SI\_5.102\_1SFG1

Consider a scenario with an independent demand of SKU FG at D location of 100 units due on 11 October and 20 October. Assume that the demand on 11 October has a higher priority than the demand on 20 October. The lead time for converting goods and souring from one location to another location is 1 day each. DepDmd MP\_SI 100 PlanOrder DepDm MP\_SI\_100 PlanOrder

MP\_SI\_5 102\_10

<!-- image -->

All the items in the network are perishable items with a shelf life duration at the highest level of network (RM at B) of 13 Days and a minimum shelf life at the lowest level (FG at D) of 8 days. BOM:InheritExpDateSw and BOM:PropagateReqExpDateSw are set as follows:

| Item               | Loc             | Subord             |   BOMNUM | InheritExpDateSw   | PropagateReqExpDateSw   |
|--------------------|-----------------|--------------------|----------|--------------------|-------------------------|
| MP_SI_ 5.102_1SFG1 | MP_SI_ 5.102_1B | MP_SI_ 5.102_1RM   |        1 | Y                  | Y                       |
| MP_SI_ 5.102_1SFG2 | MP_SI_ 5.102_1B | MP_SI_ 5.102_1RM   |        1 | Y                  | Y                       |
| MP_SI_ 5.102_1SFG  | MP_SI_ 5.102_1C | MP_SI_ 5.102_1SFG1 |        1 | Y                  | Y                       |
| MP_SI_ 5.102_1SFG  | MP_SI_ 5.102_1C | MP_SI_ 5.102_1SFG2 |        1 | Y                  | Y                       |
| MP_SI_ 5.102_1FG   | MP_SI_ 5.102_1C | MP_SI_ 5.102_1SFG  |        1 | N                  | N                       |

Since BOM:InheritExpDateSw=0 and BOM:PropagateReqExpDateSw=0 between SFG and FG, the solver does not propagate the freshness requirement from demands through the BOM to subordinates, and the expiry date from the subordinates through the BOM to the FG.

When the raw material is made available, the expiration date is calculated as sum of SchedDate and shelf life duration (06 October +13D = 19 October). The SKU FG at location D has an expiration date as BOM:InheritExpDateSw=0 between SFG and FG. Hence, the raw material plan purchase expiration date is propagated till SFG at C and the expiration date for FG is calculated separately.

Since the independent demand of FG at D is on 11 October and minimum shelf life duration is 8 days, the demand ExpDate = 11 October + 8 D = 19 October.

The independent demand requirement expiration date of FG at D is not propagated and inherited into SFG. Since the minimum shelf life for SFG at C is 3 days, the demand requirement expiration date is calculated for SFG at C as the sum of need date and minimum shelf life duration of the dependent demand (09 October +3 D = 12 October). To ensure that the raw material is available and satisfies the freshness requirement of SFG at C, the demand requirement expiration date of SFG at C is propagated and inherited into the raw material.

The solver creates a plan purchase of 100 units for RM at B that has a SchedDate of 06 October by considering the freshness requirement of finished goods at B. Based on this, the expiration date is calculated as 06 October + 13 D = 19 October and a plan order of 100 units for SFG2 at B on 07 October is created with expiration date as 19 October. For an inventory of 200 units at SFG1 at B with expiration date as 15 October, a plan arrival from B to C is created on 08 October and is utilized to produce SFG on 09 October with an expiration date of 15 October (it respects the minimum of expiration date among all the supplies).

A plan order for FG at C is created with SchedDate as 10 October with expiration date as 09 November (since the shelf life duration of FG at C is 30 days and SchedDate of FG at C is 10 October, the expiration date is calculated as 10 October + 30 D = 09 November).

A plan arrival from C to D location on 11 October is created with an expiration date of 09 November.

Similarly, the independent demand on 20 October is processed.

