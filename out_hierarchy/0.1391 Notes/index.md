## 0.1391 Notes :

- l Demand prioritization and LPOpt-MAP cleanup workflow : When the LPOpt-MAP cleanup workflow resolves infeasibilities an LPOpt generated plan, the demand priorities are respected. For demands within the same LP Layer (demands with same priorities), demands with earlier due dates (CustOrder:ShipDate and FcstOrder:NeedDate) are given more priority.
- l In the Define Optimization Goals process page, if the Respect minimum safety stock and days of coverage objective is defined between the Maximize independent demand satisfaction for layer1 (high priority demands) and Maximize independent demand satisfaction for layer2 objectives, when the LPOpt-MAP cleanup workflow resolves infeasibilities in an LPOpt generated plan, the workflow tries to meet the Respect minimum safety stock and days of coverage objective and some low priority demands may not be met.

