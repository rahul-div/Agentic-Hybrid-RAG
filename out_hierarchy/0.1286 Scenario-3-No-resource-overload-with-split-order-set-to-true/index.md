## 0.1286 Scenario 3: No resource overload with split order set to true

In this scenario, the manufacturing resources are not overloaded and do not exceed the capacity while consuming excess is controlled by the OverloadResWhileConsumingExcess property in SRE\_NODE\_ CONFIG\_PROPS. When this property is set to False and if the SplitOrderSw is set to True in production method, then the parent plan orders are not created outside the excess consumption duration while consuming excess of bulk.

If SplitOrderSw of production method is set to true then while creating the parent plan order, application does not validate whether the StartDate of the individual split orders violate the consumption duration from the bulk SchedDate. Due to which the packed-out split orders are created outside the excess consumption duration.

