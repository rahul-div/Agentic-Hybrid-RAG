## 0.798 The coverage duration logic

The Calculate Master Plan process creates supply by considering capacity and constrained purchase lead time simultaneously, so supply can be scheduled on time, early, or late, depending on the constraints. The supply scheduled date determines the start of the coverage duration.

The Calculate Master Plan process processes one demand at a time based on the demand priority. It moves through the entire supply chain to plan the supply for the demand. The high priority demand can be at a later point of time if the priority is other than the demand need date. Therefore, the start of coverage duration is dynamic; it starts whenever stock available is about to drop below zero (as close as possible).

Within a coverage duration, the first order that is placed for a SKU for a supply method is the minimum quantity + &lt;number&gt; * increment quantity, where &lt;number&gt; is the number of increments of the increment quantity required for supply to exceed the demand order. Based on the requirement, subsequent supply orders can be placed for a SKU for the same supply method. The subsequent number of supply orders placed is &lt;number&gt; * increment quantity. However, within the same coverage duration, the first supply order for a different supply method at the same SKU again has the minimum quantity. Also, supply orders that are generated in any other coverage duration (other than the current coverage duration) using the same supply method for the same SKU have a minimum quantity.

