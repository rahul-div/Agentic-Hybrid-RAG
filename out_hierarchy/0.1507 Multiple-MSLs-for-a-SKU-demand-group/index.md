## 0.1507 Multiple MSLs for a SKU demand group

In certain business scenarios, the minimum shelf life or remaining shelf life or freshness requirement varies as per customer. For example, the product when sold to customer A may have minimum shelf life requirement as 35 days, but when sold to customer B, it may be 21 days. Thus, the minimum shelf life must should be defined at SKU and customer (DmdGroup) level rather than only at SKU level.

Minimum shelf life(MSL) is the remaining shelf life or freshness remaining of a SKU. A SKU with different demand groups can have multiple MSLs.

When SKUDmdGroupParam:MinShelfLife is defined, it is considered for a customer order or forecast order with the same (Item, Loc, DmdGroup). MinShelfLife is considered from SKUPerishableParam when,

1. A DmdGroup is not defined on customer order or forecast order.
2. A matching record for Item, Loc, DmdGroup is not found in SKUDmdGroupParam for Item, Loc, DmdGroup in customer order forecast order.
3. A DmdGroup is not defined in SKUDmdGroupParam.

