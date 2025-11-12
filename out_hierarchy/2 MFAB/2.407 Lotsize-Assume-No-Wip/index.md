## 2.407 Lotsize Assume No Wip

If the option value is set to True , in the multiple sweep lot-sizing approach, during the first sweep the solver considers the WIP quantity to be insufficient to round up plans to the required level, within the production lead time, and does not allow rounding up.

If the option value is False , the solver considers the WIP quantity to be sufficient to round up plans, within the production lead time, and allows rounding up.

Default value:

False

