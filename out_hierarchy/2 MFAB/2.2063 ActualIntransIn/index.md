## 2.2063 ActualIntransIn

The total actual intransits arriving at the destination SKU in this period that is used to meet the demand of this item. The system calculates this value based on values in the VehicleLoad and VehicleLoadLine tables where the destination is this SKU, VehicleLoad:SourceStatus is 2 or 3 (Shipped), and VehicleLoad:DestStatus is 1 (Not Received) or 2 (Received, but not part of destination on hand).

