## 0.1163 Notes :

- l This feature is not applicable to demands with quantity less than one. In this case, the slice factor is considered as one. For example, if there are demands with quantities 0.8, 0.9, and so on and the supply available is 0.8, the entire supply is consumed by any one demand based on the sorting order of the demands. If there is no deterministic sorting order even after the various conditions of a rule are applied, the default sorting order is applied based on the CalcPriority, NeedDate, DmdType, Item, Loc, SeqNum, ExtOrderID columns of the IndDmdView table.
- l To apply fair-share to demands grouped based on a rule, enter an appropriate Priority . If you do not specify a priority (or if you specify Priority as zero), the demands in the rule are considered as least priority demands and are processed at last without fair sharing.
- l If there is only one rule with Priority as zero and if fair-share must be applied to the demands of this rule, select the Fair Share Override check box in the Generate Master Plan (MAP) process page.
- l To disable fair-share, in the Generate Master Plan (MAP) process page select the Fair Share Override check box and enter 1 in the Slice Factor field.

