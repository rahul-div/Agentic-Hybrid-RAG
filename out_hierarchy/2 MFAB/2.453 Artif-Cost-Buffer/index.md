## 2.453 Artif Cost Buffer

Previously, to calculate the cost of a raw material SKU the consuming and producing flows of the SKU were required. For a SKU, if the supply is infinite or through a Supply Inventory calendar, there are only consuming flows. Therefore to calculate cost, an artificial buffer and operation had to be created for the SKU. Currently, it is not necessary to create the artificial buffer structure.

If the option value is True , it indicated to LPOpt that an artificial cost buffer exists and LPOpt removes the extra buffer and operation when planning.

Default:

True

