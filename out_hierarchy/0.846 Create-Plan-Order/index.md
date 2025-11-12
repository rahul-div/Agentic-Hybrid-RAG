## 0.846 Create Plan Order

The expiration date of the plan order is set to the sum of the scheduled date and shelf life duration. A new plan order is created so that its expiration date is on or later than the expiration date of demand. This is valid for all demands except safety stock demand. For safety stock demand, a plan order is created so that its unusable date (that is, Minimum shelf life duration subtracted from the sum of scheduled date and shelf life duration) is on or later than the safety stock demand requirement expiration date.

For subordinate (BOM) items, PlanOrder:ExpDate is on or later than the need date of sum dependent demand (DepDmdStatic:StartDate) and minimum shelf life duration.

Due to the capacity constraints, while pre-building, if PlanOrder:ExpDate is earlier than the expiration date of demand (for all demands except safety stock demand), the supply is cancelled. An exception (SKUException) is generated in order to identify that the demand is not met as it is unable to meet shelf life requirements. An exception is also generated in ExceptionOrderRelation. For safety stock demand, the unusable date is considered instead of the expiration date.

