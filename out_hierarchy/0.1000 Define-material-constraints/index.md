## 0.1000 Define material constraints

- l You can use the NoNewSupplyDate fields (Sourcing:NoNewSupplyDate, ProductionMethod:NoNewSupplyDate, and PurchMethod:NoNewSupplyDate) to specify a date, starting from the plan start date, until which no new material supply is created. Specify the Start date value in the Generate Master Plan process page.
- l You can use the SKUPlanningParam:MfgFrzDur column to enter a freeze duration for a SKU. No new production, sourcing, or purchase orders are created to be available during the freeze duration.
- o For Deep Tree, the freeze duration starts on Loc:FrzStart. If FrzStart is blank, the Loc:OHPost value is used as the freeze duration start date. If Loc:OHPost is also blank, the SKU:OHPost value is used as the freeze duration start date.
- o For LPOpt and MAP, if a freeze duration is mentioned, it starts from the Start date value in the Generate Master Plan process page.

