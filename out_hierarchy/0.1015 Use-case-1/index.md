## 0.1015 Use case 1

Calculate the storage requirement when the storage class is defined as 1, that is, volume-based storage for finished goods at the distribution center.

The data setup for the use case is as follows:

- l Storage resource with type is 9.
- l Storage class is defined as 1 in the Res table, which is volume-based storage.
- l Distribution center has a volume capacity of 500 cubic meter.
- l Inventory available on Finished Good (FG) at distribution center is 200 and 300 units on 1 June 2021 and 5 June 2021 respectively.
- l Calendar type is defined as 14.
- l Customer orders are placed for finished good at Distribution Center (DC) for 100 units from 20 June 2021 to 24 June 2021.

The storage requirement for storage resource starts when the inventory is available at DC, which is on 1 June 2021 for 200 units by creating a resource load with LoadQty as 200 from 1 June 2021 to 4 June 2021 and 500 from 5 June 2021 to 9 June 2021.

The vehicle load line defined for the FG with ShipDate is 9 June 2021 and ArrivDate is 10 June 2021 at DC. The application creates the resource load details for the storage resource from 10 June 2021 with 600 till the time an independent demand is not placed at the DC.

When an independent demand is placed for finished goods at the DC for 100 units at 20 June 2021, deep tree creates a resource load with LoadQty as 500, which is calculated as (600-100). Similarly, when an independent demand is placed on 21 June 2021, the application creates a resource load with LoadQty as 400, and so on.

