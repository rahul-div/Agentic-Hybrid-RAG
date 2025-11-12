## 0.701 Run Calculate Masterplan process

After you set database parameters to manage your product transitions, run the Calculate Masterplan process. Calculate Masterplan processes the Supersession for all relationships that are effective in the Supersession table.

The logic inventory consumption in Calculate Masterplan process is as follows:

1. Check if the item has any effective Supersession relationships from any of the other products.
2. If there are any items that are superseded by the demand item, sort the items in the order of Supersession priority.

3. If any of the superseded items have excess inventory, consume each of their inventory until the inventory is exhausted or demand is met.
4. After consuming all the superseded item inventory, consume the demand item inventory at the location.
5. If the demand is still not met, create replenishments according to the rules of Calculate Masterplanning process to create new replenishment respecting constraints.

As explained before, when there are Supersession relationships between the items, the old item inventory is used before generating the replenishments for the new items. Therefore, it is important to prioritize the demands of the old item before the new item, so that the old item demands are all met before any excess inventory is allocated to the new item.

When replacing a product (Obsolete supersession), the obsolete item's demands must be prioritized before the new items.

When promoting a product or having circular Supersession relationships, the independent demands must be prioritized across these items in the time phased manner of supersession relationships. Consider the Supersession relationship of A to B and then B to A. The prioritization rules must be considered in the following order:

1. The independent demand for item A prior to supersession effective date to item B.
2. The independent demands for item B.
3. The independent demands for item A needed after the expiry of Supersession from B.

In this case, if the independent demands for item A for the entire horizon are prioritized higher than item B, the independent demands for item A after supersession consumes the inventory of item A before supersession or promotion of item B, and item B may not be able to utilize any of the excess inventory of item A.

This ensures that the demands of old items are met before allocating their supplies to the new item.

