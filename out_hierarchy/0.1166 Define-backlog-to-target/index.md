## 0.1166 Define backlog to target

At times, the following two dates are associated with demands:

- l NeedDate or ShipDate: The date by which the customer needs the demand (CustOrder:ShipDate or FcstOrder:NeedDate) to be met.
- l Target date: A date that is earlier than the NeedDate by SKUDemandParam:TargetEarlyDur. It is the date by which it is good to have the demand met.

If sufficient supply is available early, the customer may intend that the demand be delivered closer to the target date if it does not delay delivery commitments with respect to NeedDate or ShipDate of other demands.

Deep Tree, MAP, SPARQ

Do not support the feature

LPOpt

If the Plan independent demand closer to target date for layer objective is part of the objective set defined in Define Optimization Goals process page, for all demand orders in the specified layer, LPOpt tries to meet the demand quantity by CustOrder:ShipDate - CustOrder:TargetEarlyDur (for the customer orders) and FcstOrder:NeedDate - SKUDemandParam:TargetEarlyDur (for forecasts).

