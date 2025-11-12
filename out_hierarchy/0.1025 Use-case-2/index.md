## 0.1025 Use case 2

Calculate the storage requirement when the storage class is defined as 2, that is, units per pallet storage for finished goods at the distribution center.

The data setup for the use case is as follows:

- l Storage resource with type is 9.
- l Storage class is defined as 2 in Res table, which is units per pallet-based storage.

Values

Details Page

Refresh

Scenario

Live

More Actions

Related Pages

Search

RESPROMPT (P)|

Hierarchy

Filter

Calendar:

DAYS

?

Start date:

- l Unitsperpallet is defined as 100 in item table.
- l Distribution center has volume capacity of 500 CM.
- l Inventory available on FG at DC is 200 and 300 units on 1 June 2021 and 5 June 2021 respectively.
- l Calendar type is defined as 14.
- l Customer orders are placed for FG at DC for 100 units from 20 June 2021 to 24 June 2021.

Note : If storage class is 2 (units per pallet), then LoadQty in the resource load details table is calculated as SupplyQty / Unitsperpallet .

The storage requirement for storage resource starts when inventory is available at DC, which is on 1 June 2021 for 200 units by creating a resource load details with LoadQty as 2 (SupplyQty/Unitsperpallet = 200/100) from 1 June 2021 to 4 June 2021 and LoadQty as 5 from 5 June 2021 until an independent demand does not place at DC.

When an independent demand is placed for finished goods at the DC for 100 units at 20 June 2021, deep tree creates a resource load with LoadQty as 5, which is calculated as (600-100/100). Similarly, when an independent demand is placed on 21 June 2021, the application creates a resource load details with LoadQty as 4, and so on.

