## 0.631 Define a purchase method

Purchase involves procurement of raw materials and manufactured parts at a location.

<!-- image -->

To define a purchase method, populate the PurchMethod table, which defines the items purchased through a specific vendor and the purchase method lead time. To define the time validity of a purchase method, use the PurchMethod:Eff and PurchMethod:Disc columns. To represent the minimum, increment, and maximum lot-sizing parameters for a purchase method, populate the PurchMethod:MinOrderQty, IncOrderQty, and MaxOrderQty columns respectively. Specify the finish calendar in the PurchMethod:ArrivCal column.

Note : Maximum lot-sizing and arrival calendar are applicable only for the Deep Tree solver in ESP.

To add or edit values in these tables, use Flexible Editor. For more information, see Work with Flexible Editor pages.

