## 0.983 Define safety stock bands

Use the SSBand table to define safety stock bands that enable fair-sharing of an item across multiple locations, if the item is in short or excess supply during safety stock planning.

Use the SSBand:SSBand field to specify if the band defined is a minimum or maximum band. In a shortage situation you can define a minimum band to ensure that the available supply is fair-shared across locations such that the minimum safety stock level is met to the maximum possible extent. In an excess situation you can define a maximum band to ensure that the available supply is fair-shared such that the maximum safety stock level is not exceeded to the maximum possible extent. Use the SSBand:SSBand field to specify the different fair-share levels.

When the SSBand:Type is 1 (minimum), the Band0 value must be greater than or equal to Band1 value, Band1 value must be greater than or equal to Band2 value, and so on. The Band0 value is the minimum safety stock target value specified in SKUEffInventoryParam:MinSSQty. When the SSBand:Type is 2 (maximum), the Band1 value must be less than or equal to Band2 value, Band2 value must be less than or equal to Band3 value, and so on. The Band99 value is the maximum on-hand quantity value specified in SKUEffInventoryParam:MaxOHQty.

