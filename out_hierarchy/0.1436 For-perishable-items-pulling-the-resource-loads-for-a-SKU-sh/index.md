## 0.1436 For perishable items pulling the resource loads for a SKU should consider minimum between LookAheadDur (LAD) and Shelf life

The perishable resource loads cannot be loaded earlier than ResLoadDetail: DmdExpDate minus SKUPerishableparam: ShelfLifeDur.

If the SKU for a family cannot be pulled for not meeting the criteria, the other SKUs of the same family to be pulled until minimum run length is achieved and then proceed to the next family selection.

Note : In OPC, critical resource identified is a bottleneck, and there may be shelf life constraints; hence, all other constraints such as MeetLateDur, prebuild control should be tuned accordingly.

