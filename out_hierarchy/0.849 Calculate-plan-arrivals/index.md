## 0.849 Calculate plan arrivals

In Enterprise Supply Planning, the creation of Plan Arrivals is governed by the requirement expiration date - the date till which the product must not expire when it reaches the demand location.

Plant

Replen type S5KUs

LT - 2D

DC

LT - 2D

Warehouse

Demand SKU

Demand Units

"Time

200 Exp on

13-Apr

A

For a scenario wherein a plant caters supply to the demands being placed at multiple distribution centers or warehouses, the respective requirement expiration dates are considered while planning the supply. This is because different independent demand locations can have different freshness requirements. Similarly, when there is more than one plant providing supply to a specific distribution center or warehouse, every supply is identified with its correct expiration date as different production facilities can have different supply expiration dates. If these multiple plants feed supplies to one plan arrival at source, the expiration date for this plan arrival is tagged as minimum expiration date among the supplies that are pegged to the plan arrival at source. SLD-12D

MSL-2D

Thus, plan arrivals are created by Enterprise Supply Planning for distribution demands only when it has a supply from a plant having expiration date sufficient to meet the requirement expiration date at the demand location. 100 100

Example 1

<!-- image -->

The expiration date of the plan order at the plant is calculated as the sum of PlanOrder Scheddate and shelf life duration mentioned on that SKU. The same ExpDate is propagated downwards across all the levels, irrespective of the shelf life duration mentioned on various SKU levels. The requirement expiry date at the warehouse is calculated as the sum of independent demand NeedDate and minimum shelf life duration mentioned at the warehouse level, where the same requirement ExpDate is propagated upwards across all the levels irrespective of minimum shelf life duration mentioned on various levels.

In this example, demands are placed on SKU A at warehouse on 7th and 9th April with quantities of 100 each respectively. When processing demand for SKU A, as the lead time is 2 days from DC to warehouse and 2 days from plant to DC, it places a distribution demand at DC for 100 units (MajorShipQty is defined as 100 units at the warehouse location), and at plant, for 150 units (MajorShipQty is defined as 150 units at the DC location). Both the distribution demands at DC and plant have same demand requirement expiration date populated from the independent demand at the warehouse location

200 Exp on

15-Apr

PM Min - 200, Inc-

100

SLD-10D

Plant

Replen type 55KUs

LT - 2D

DC

(calculated as the sum of independent demand need date and minimum shelf life duration placed on the independent demand SKU). It creates a PlanOrder for the Production Method minimum quantity of 200 units, SchedDate as 3rd April, and the expiration date of the plan order is calculated as 13th April (sum of Plan Order SchedDate 3rd April and ShelflifeDur of 10 days). The validity of the plan order is selected against the distribution demand requirement expiration date.

LT - 2D

Warehouse

Demand SKU

Demand Units

Priority

. Time

If the plan order is a valid supply for the distribution demand placed at plant, a plan arrival from plant to DC is created. Based on the plan order created at plant, plan arrival has the same expiration date as that of plan order. Another plan arrival from DC to warehouse is created with the same expiration date as plan arrival expiration date from plant to DC, based on the independent demand placed on warehouse location.

Example 2 Populating PlanArriv: ExpDate when the parent supply at immediate upstream level is removed or 100 100 300

