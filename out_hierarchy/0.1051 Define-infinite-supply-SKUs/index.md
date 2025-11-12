## 0.1051 Define infinite supply SKUs

For the most upstream SKU, in SKU:InfiniteSupplySw enter 1 for the supply of the SKU to be considered as infinite. If the supply at a SKU is based on SKU:InfiniteSupplySw and the Supply Inventory calendar, the Supply Inventory calendar is ignored. If there is a purchase method defined for the SKU, the supply is based on the purchase method and SKU:InfiniteSupplySw and the Supply Inventory calendar are ignored.

For a SKU, if inventory is available or an alternate component is modeled and for the same SKU SKU:InfiniteSupplySw is 1 , when the Generate Master Plan process is run, the inventory or the alternate component for the SKU is not considered and the ESP engine creates supply for the total requirement.

