## 2.602 Chapter 4. Generate a master plan

<!-- image -->

Here, for the demand on 4th Nov of quantity 200, RP considers the highest priority supply method (production method) within the effective period. The production method A1 creates the requirement, and capacity is loaded using resource R1 for two days (3th and 4th Nov).

For SKU A demand on 6th Nov of quantity 800, RP again considers the highest priority production method and starts loading. When loading on resource R1, since the capacity is available only on 5th and 6th Nov, 100 each day, the order can load a maximum quantity of 200. For the remaining quantity of 600, the resource is overloaded.

Once loading is complete and requirement is created, a dependant demand is created at the start of the bucket, which is 2nd Nov. The dependant demands created on 2nd Nov, for the first demand for quantity 200 on 4th Nov, and for the second demand for quantity 800 on 6th Nov, are aggregated to a total dependant demand of 1000.

1000

ocenuno &lt;. negurement pran wien constramts ma aata mouer

Purch lead time

400

200

Purchase Lead

Time = 40

PM Min =100

PM Inc =100

RES Cap 200/day

PM Min=200

PM Inc =100

RES Cap 100/day

1.18OMgA

Scenario 2: Requirement plan with constraints in a data model

400

closed

200

<!-- image -->

SKU 1FG@A has a freeze duration of 5 days and a Production Method (PM) with Min Qty 200 and Inc Qty 100 units. The resource associated with the PM of 1FG has a daily capacity of 0 units from Day 1 (D1) and 100 from D6. The subordinate for 1FG@A is 1BOM@A, with a PM of Min Qty 100 and Inc Qty 100 units. The resource associated with the PM of 1BOM has a daily capacity of 200 units from D1. The subordinate for 1BOM@A is 1.1BOM@A, with a purchase lead time of 4 days and the associated ArrivCal having D3, D4 and D5 closed.

Here, the OHPost date is D1 and the independent demands have priorities assigned to them. SKU 1FG@A has three independent demands of quantity 200 units on D4, D7 and D10, with priorities 2, 1 and 3 assigned to them respectively. There is no meet late duration attached to these demands.

The independent demand on D4, despite having priority 2, is processed first, as RP processes demands based on need dates. While processing this, RP encounters the freeze duration for the SKU 1FG@A, and is unable to create the production requirement on the need date (D4). The planning engine carries the requirement to the next time bucket and tries to plan for the cumulative demand quantity till that day. On D5 also, RP encounters the freeze duration and carries the D4 demand to D6. On D6, the production requirement is still not created as the Min Qty defined on the PM is 200 units while the daily capacity available on the resource is only 100. So, the demand is carried over to D7.

On D7, with an existing demand of 200 units, the cumulative requirement for that day is 400 (200 of D4 + 200 of D7). Now, production requirement has to be created for 400 units while the capacity available

€

scenario 5. nequirement pian with perisnable Items

200 Expire on D13

200 Expire on D17

ProductionMethod

Min Qty = 200

SLD = 100

till D7 is only 200. So, the system creates a production requirement of 200 units respecting the Min Qty defined on the PM and utilizes the resource capacity. It then creates another production requirement of 200 units and overloads the resource such that a total of 400 units is available on D7. Next, it processes the demand on D10 and creates a production requirement of 200 units, loading the resource on D9 and D10. SLD = 15D

Thus, for SKU 1BOM@A, there is a dependent demand requirement on D5 and D9 for 400 and 200 units respectively. For the production requirement on D5, the resource is loaded till D3; for the production requirement on D9, it is loaded till D8. 100 Expire 100 Expire MajorShipQty = 100

For SKU 1.1BOM@A, a dependent demand requirement is placed on D3 for 400 units. However, since the lead time defined on the purchase method is 4 days, the purchase requirement cannot be created on D3. The demand is carried over to D4, where the purchase requirement is to be created considering the lead time. However, the purchase requirement cannot be created again, as on D4, the ArrivCal attached to the purchase method is closed from D3 to D5. The purchase requirement for 1.1BOM@A is thus created on D6, respecting the ArrivCal.

Scenario 3: Requirement plan with perishable items

<!-- image -->

Here, a warehouse (WH) has independent demands for item 1FG and supply is sourced to it from a Distribution Center (DC). The DC in turn gets supply from the plant, where the item is produced, using the production method for SKU 1FG@Plant. The transport lead times from the WH to the DC and from the plant to the DC are 2 days each. 1FG is perishable, and has the following perishable parameters at different locations:

- l 1FG@WH: MinShelfLife (MSL) is 2 days and ShelfLifeDuration (SLD) is 12 days
- l 1FG@DC: MSL is 3 days and SLD is 15 days
- l 1FG@Plant: MSL is 5 days and SLD is 10 days

Here, there are two independent demands on D7 and D11 for SKU 1FG@WH of quantity 100 units each. To meet these demands, distribution requirements are created from the DC to the WH for 100 units each, with SchedArriveDate D7 and D11, and expiry dates D19 (SchedArriveDate D7 + 12 days SLD) and D23 (SchedArriveDate D11 + 12 days SLD) respectively. The PlanShip demands for these two distribution requirements are placed at the DC, on the NeedShipDates of D5 and D9, and is catered with two distribution requirements from the plant to the DC of 150 units each, respecting the sourcing Min Qty, with SchedArriveDate D5 and D9, and expiry dates D20 (SchedArriveDate D5 + 15 days SLD) and D24 (SchedArriveDate D9 + 15 days SLD) respectively. The PlanShip demands placed at the plant due to these two distribution requirements of 150 units each are catered by creating two production requirements of 200 units each, using the production method at the plant, and respecting the Min Qty defined in that. These two production requirements have SchedDate D3 and D7, and the respective expiry dates D13 (SchedDate D3 + 10 days SLD) and D17 (SchedDate D7 + 10 days SLD).

Thus, the difference in the planning for the distribution demands, in terms of RP, is that instead of propagating the supply expiry date from the source location to downstream the supply chain, the expiry date is calculated by adding the SLD of the SKU to the SchedArriveDate in the distribution requirement. Similarly, the requirement expiry date for the independent demand is not propagated upstream the supply chain. Instead, it is calculated, at each level, as the sum of the NeedShipDate of the distribution demand and the MSL duration defined for the SKU.

