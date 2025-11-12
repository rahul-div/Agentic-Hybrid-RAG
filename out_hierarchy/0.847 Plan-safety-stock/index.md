## 0.847 Plan safety stock

The process to maintain the safety stock level for perishable items is different than for non perishable items. Safety stock must be maintained over the entire planning horizon. When the item is perishable and the supply created for the safety stock order expires before the StockOrder:AvailDate, then multiple replenishments are needed for a single safety stock in the planning horizon.

Creation of stock order (generate safety stock orders process) is still the same, which means, there are no multiple stock order demands created due to minimum shelf life and shelf life requirements. However, multiple replenishments are created for a single safety stock demand to satisfy minimum shelf life and shelf life requirements.

