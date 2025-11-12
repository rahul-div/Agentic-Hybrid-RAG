## 0.984 Notes

- l If the ordering of values is not as expected, for example, if the SSBand:Type is 1 and the Band1 value is greater than or equal to Band0 value, the solver might replace the Band1 value with the Band0 value.
- l LPOpt planning can support more than 10 min bands in the SSBand table but pegging to min safety stock bands (with Generate Safety Stock Band Pegging on Generate Master Plan (LPOpt) page) is supported only for 10 min bands (min band1 to min band10) in the SSBand table. Min band0 is the value specified in the SKUEffInventoryParam.MinSSQty. Similarly, LPOpt planning can support more than 10 max bands in the SSBand table but pegging to max safety stock bands (with Generate Safety Stock Band Pegging on Generate Master Plan (LPOpt) page) is supported only for 10 max bands (max band98 to max band89) in the SSBand table. In case of bad data (outside range), it will populate DmdType as 3 (for min) and 12 (for max). Max band99 is the value specified in the SKUEffInventoryParam.MaxOHQty. It is not recommended to define many safety stock bands when the number of safety stock bands are increased, LPOpt can become slower.

Deep Tree, MAP, SPARQ Do not support this feature.

