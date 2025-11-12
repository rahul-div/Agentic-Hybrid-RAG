## 2.2006 Actual Intransits

The total intransits arriving at a destination SKU in the period that are used to meet the demand of the item. The system calculates this value based on values in the VehicleLoad and VehicleLoadLine tables where the destination is the SKU, VehicleLoad:SourceStatus is 2 or 3 (Shipped), and VehicleLoad:DestStatus is 1 (Not Received) or 2 (Received, but not part of destination on hand).

