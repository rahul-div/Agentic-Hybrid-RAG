## 0.1501 Customer Commit Point workflow in MAP

A customer commit point (CCP) is an intermediate component SKU used for forecast netting. The inventory at such SKUs is used as component in multiple finished goods downstream. The finished goods are assembled to order based on the actual customer order.

To enable the CCP workflow, set SKUDemandParam:CCPSw to 1 at least for one SKU. However, to disable it, ensure that SKUDemandParam:CCPSw=0 for all the SKUs.

